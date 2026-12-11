from contextlib import contextmanager
import gc
import time
import math
from pathlib import Path
import os

import torch
import deepspeed.comm.comm as dist
import imageio
from safetensors import safe_open


DTYPE_MAP = {
    'float32': torch.float32,
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'float8': torch.float8_e4m3fn,
    'float8_e4m3fn': torch.float8_e4m3fn,
    'float8_e5m2': torch.float8_e5m2,
}
VIDEO_EXTENSIONS = set()
for x in imageio.config.video_extensions:
    VIDEO_EXTENSIONS.add(x.extension)
    VIDEO_EXTENSIONS.add(x.extension.upper())
AUTOCAST_DTYPE = None


def get_rank():
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


@contextmanager
def zero_first():
    if not is_main_process():
        dist.barrier()
    yield
    if is_main_process():
        dist.barrier()


@contextmanager
def one_at_a_time():
    for i in range(int(os.environ['LOCAL_SIZE'])):
        if i == int(os.environ['LOCAL_RANK']):
            yield
        dist.barrier()


def empty_cuda_cache():
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def log_duration(name):
    start = time.time()
    try:
        yield
    finally:
        print(f'{name}: {time.time()-start:.3f}')


def load_safetensors(path):
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    return tensors


def load_state_dict(path):
    path = str(path)
    if path.endswith('.safetensors'):
        sd = load_safetensors(path)
    else:
        sd = torch.load(path, weights_only=True)
    for key in sd:
        if key.endswith('scale_input') or key.endswith('scale_weight'):
            raise ValueError('fp8_scaled weights are not supported. Please use bf16 or normal fp8 weights.')
    return sd


def iterate_safetensors(path):
    path = Path(path)
    if path.is_dir():
        safetensors_files = list(path.glob('*.safetensors'))
        if len(safetensors_files) == 0:
            raise FileNotFoundError(f'Cound not find safetensors files in directory {path}')
    else:
        if path.suffix != '.safetensors':
            raise ValueError(f'Expected {path} to be a safetensors file')
        safetensors_files = [path]
    for filename in safetensors_files:
        with safe_open(str(filename), framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.endswith('scale_input') or key.endswith('scale_weight'):
                    raise ValueError('fp8_scaled weights are not supported. Please use bf16 or normal fp8 weights.')
                yield key, f.get_tensor(key)


def round_to_nearest_multiple(x, multiple):
    return int(round(x / multiple) * multiple)


def round_down_to_multiple(x, multiple):
    return int((x // multiple) * multiple)


def time_shift(mu: float, sigma: float, t: torch.Tensor):
    return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15):
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


# Anchors for the cosine_mix quantile map (piecewise-linear interpolation).
# Tuned so 12 stratified draws produce the target 12-step Euler influence
# profile 10.5, 10.3, 10.0, 9.8, 9.6, 9.3, 8.9, 8.5, 7.9, 6.7, 4.7, 1.8 %:
# front-loaded like the cosine map, with logit_normal(s=2.25)-style total
# coverage (98%) and a gentle finish.
COSINE_MIX_Q_ANCHORS = (0.0, 1 / 24, 3 / 24, 5 / 24, 7 / 24, 9 / 24, 11 / 24, 13 / 24, 15 / 24, 17 / 24, 19 / 24, 21 / 24, 23 / 24, 1.0)
COSINE_MIX_T_ANCHORS = (0.0, 0.018, 0.065, 0.132, 0.211, 0.296, 0.385, 0.478, 0.574, 0.672, 0.772, 0.875, 0.980, 1.0)


def cosine_mix_icdf(q):
    """Quantile (inverse CDF) function of the 'cosine_mix' timestep distribution:
    a piecewise-linear quantile map, front-loaded (heaviest influence at the
    high-noise start, smooth glide, gentle low-noise finish)."""
    q = q.clamp(0.0, 1.0)
    anchors_q = torch.tensor(COSINE_MIX_Q_ANCHORS, device=q.device, dtype=q.dtype)
    anchors_t = torch.tensor(COSINE_MIX_T_ANCHORS, device=q.device, dtype=q.dtype)
    idx = (torch.searchsorted(anchors_q, q, right=True) - 1).clamp(0, len(COSINE_MIX_Q_ANCHORS) - 2)
    q0, q1 = anchors_q[idx], anchors_q[idx + 1]
    t0, t1 = anchors_t[idx], anchors_t[idx + 1]
    return t0 + (t1 - t0) * (q - q0) / (q1 - q0)


def get_t_distribution(model_config):
    timestep_sample_method = model_config.get('timestep_sample_method', 'logit_normal')

    n_buckets = 10_000
    delta = 1 / n_buckets
    min_quantile = delta
    max_quantile = 1 - delta
    quantiles = torch.linspace(min_quantile, max_quantile, n_buckets)

    if timestep_sample_method == 'logit_normal':
        dist = torch.distributions.normal.Normal(0, 1)
        t = dist.icdf(quantiles)
        sigmoid_scale = model_config.get('sigmoid_scale', 1.0)
        t = t * sigmoid_scale
        t = torch.sigmoid(t)
    elif timestep_sample_method == 'uniform':
        dist = torch.distributions.uniform.Uniform(0, 1)
        t = dist.icdf(quantiles)
    elif timestep_sample_method == 'cosine_mix':
        # sigmoid_scale does not apply to this method
        t = cosine_mix_icdf(quantiles)
    else:
        raise NotImplementedError()

    return t


def slice_t_distribution(t, min_t=0.0, max_t=1.0):
    start = torch.searchsorted(t, min_t).item()
    end = torch.searchsorted(t, max_t).item()
    return t[start:end]


def sample_t(t, batch_size, quantile=None):
    if quantile is not None:
        i = (torch.full((batch_size,), quantile) * len(t)).to(torch.int32)
    else:
        i = torch.randint(0, len(t), size=(batch_size,))
    return t[i]
