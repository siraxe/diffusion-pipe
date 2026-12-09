import os
import sys
import types
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/ComfyUI'))

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm
import comfy_kitchen as ck

from models.base import ComfyPipeline, make_contiguous, PreprocessMediaFile, ModelWrapper
from utils.common import AUTOCAST_DTYPE, get_lin_function, time_shift, one_at_a_time, round_down_to_multiple, is_main_process
from utils.offloading import ModelOffloader
import comfy.latent_formats
import comfy.model_management
import comfy.ldm.minimax.model
from comfy.ldm.modules.attention import ComfyAttention, AttentionTensorContainer, optimized_attention
from comfy.ldm.minimax.model import (
    PackedLayout, SEG_TAG, time_shift_sigma, VISUAL_COND_TIMESTEP, AUDIO_COND_TIMESTEP, patchify_video, pack_audio,
    rope_rotation_table, unpatchify_video, unpack_audio, MLP, AdalnProj,
)
import comfy.text_encoders.minimax

FRAMERATE = 24  # fixed for this model
# short edge of the copy of a control (reference) image shown to the Qwen3-VL text encoder
VISION_SHORT_EDGE = 1024
# picture label for edit conditioning; the video arch uses angle brackets, unlike the image arch
PICTURE_LABEL = '<Picture %d>: '


class MiniMaxH3ClipModel(comfy.sd1_clip.SDClipModel):
    def __init__(self, device="cpu", layer="last", layer_idx=None, dtype=None, model_options={}):
        super().__init__(device=device, layer="last", layer_idx=None, textmodel_json_config={},
                         dtype=dtype, special_tokens={"pad": 151643}, layer_norm_hidden_state=False,
                         model_class=comfy.text_encoders.minimax.MiniMaxQwen3VL, enable_attention_masks=True,
                         return_attention_masks=True, model_options=model_options)

    def encode_token_weights(self, token_weight_pairs):
        out = super().encode_token_weights(token_weight_pairs)
        tags = getattr(self.transformer, "last_token_tags", None)
        if tags is not None:
            extra = out[2] if len(out) > 2 and isinstance(out[2], dict) else {}
            extra["minimax_token_tags"] = tags
            out = (out[0], out[1], extra)
        return out

# enable attention masks
comfy.text_encoders.minimax.MiniMaxH3ClipModel = MiniMaxH3ClipModel


def _mod_scale_shift(h, shift, scale, segments):
    dtype = h.dtype
    pieces = []
    # segments: [(start, stop, mod_row)] covering h contiguously.
    for a, b, row in segments:
        piece = h[:, a:b] * (1.0 + scale[:, row, None].to(dtype)) + shift[:, row, None].to(dtype)
        pieces.append(piece)
    return torch.cat(pieces, dim=1)

def _mod_gate(x, gate, other, segments):
    dtype = x.dtype
    pieces = []
    # other is the fresh attn/mlp output: accumulate the gated residual into the stream in place, one fused kernel per segment
    for a, b, row in segments:
        piece = x[:, a:b] + other[:, a:b] * gate[:, row, None].to(dtype)
        pieces.append(piece)
    return torch.cat(pieces, dim=1)

# patch these to remove in-place operations which break backward pass
comfy.ldm.minimax.model._mod_scale_shift = _mod_scale_shift
comfy.ldm.minimax.model._mod_gate = _mod_gate


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = operations.Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = operations.Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        self.to_gate_compress = None
        if gate_compress:
            # VSA gate, unused by the dense forward; consumed by sparse attention patches
            self.to_gate_compress = operations.Linear(hidden, inner, bias=False, dtype=dtype, device=device)

    def forward(self, x, rope_freqs=None, attention_mask=None, transformer_options={}):
        b, s = x.shape[:2]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.view(b, s, self.heads, self.head_dim)
        if rope_freqs is not None:
            # fused per-head RMSNorm + partial split-half rope, in  on the qkv buffer
            q = q.view(b, s, self.heads, self.head_dim)
            k = k.view(b, s, self.heads, self.head_dim)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            # this is seemingly the only way to force eager
            q, k = ck.backends.eager.rope.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
        else:
            q = self.q_norm(q.view(b, s, self.heads, self.head_dim))
            k = self.k_norm(k.view(b, s, self.heads, self.head_dim))

        q = AttentionTensorContainer(q.transpose(1, 2))
        k = AttentionTensorContainer(k.transpose(1, 2))
        v = AttentionTensorContainer(v.transpose(1, 2))
        out = optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention, mask=attention_mask, skip_reshape=True, transformer_options=transformer_options)
        return self.out_proj(out)

# Patch to force eager rms_rope_split_half so backward works. Even using offical methods to set 'eager' in comfy kitchen doesn't work.
comfy.ldm.minimax.model.Attention = Attention

# Keep inference-only attention kernels (embedded in quantized checkpoints as a config
# buffer, and also present in DeepSpeed resume checkpoints) out of training.
_orig_comfy_attn_load_from_state_dict = ComfyAttention._load_from_state_dict

def _trainable_comfy_attn_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
    _orig_comfy_attn_load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
    self.function = None
    self.method = None

ComfyAttention._load_from_state_dict = _trainable_comfy_attn_load_from_state_dict


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = operations.Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype, device=device)

    def forward(self, t_emb):
        # [B, M, t_dim] -> expand tensors of [B, M*modalities, hidden]
        x = self.linear(nn.functional.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0], x.shape[1] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)

# batch dimension
comfy.ldm.minimax.model.AdalnProj = AdalnProj


def _mod_scale_shift_rows(h, shift, scale, mod_row):
    # per-token mod rows: h (B, S, D), shift/scale (B, R, D), mod_row (B, S) ints into R
    dim = h.shape[-1]
    gather_idx = mod_row.unsqueeze(-1).expand(-1, -1, dim)
    s = scale.gather(1, gather_idx).to(h.dtype)
    sh = shift.gather(1, gather_idx).to(h.dtype)
    return h * (1.0 + s) + sh


def _mod_gate_rows(x, gate, other, mod_row):
    dim = x.shape[-1]
    g = gate.gather(1, mod_row.unsqueeze(-1).expand(-1, -1, dim)).to(x.dtype)
    return x + other * g


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 apply_silu=True, adaln_dtype=None, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, gate_compress=gate_compress,
                              dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)

    def forward(self, x, t_emb, mod, rope_freqs, transformer_options={}, attention=None, attention_mask=None):
        attention = self.attn if attention is None else attention
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        if torch.is_tensor(mod) and mod.dim() == 2:
            # training path: per-token mod rows (B, S). Required for edit training, where the
            # vision-token tag runs in the text span differ per example, so segment lists can't
            # be shared across the batch.
            h = _mod_scale_shift_rows(self.norm1(x), shift_msa, scale_msa, mod)
            x = _mod_gate_rows(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options, attention_mask=attention_mask), mod)
            h = _mod_scale_shift_rows(self.norm2(x), shift_mlp, scale_mlp, mod)
            return _mod_gate_rows(x, gate_mlp, self.mlp(h), mod)
        # comfy inference path: segment lists [(start, stop, mod_row)]
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod)
        x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options, attention_mask=attention_mask), mod)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod)
        return _mod_gate(x, gate_mlp, self.mlp(h), mod)

# add attention_mask
comfy.ldm.minimax.model.DiTBlock = DiTBlock


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None, pdd_steps=1,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.video_dim = video_dim
        self.norm = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)
        # output heads are the checkpoint's fp32 island; norm/adaln are stored at model dtype.
        # ComfyUI's MiniMaxH3Model always passes pdd_steps here (1 for video checkpoints).
        self.video_out = operations.Linear(hidden, video_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)
        self.audio_out = None
        if audio_dim is not None:
            self.audio_out = operations.Linear(hidden, audio_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)

    @property
    def pdd_steps(self):
        return self.video_out.weight.shape[0] // self.video_dim

    def forward(self, x, t_emb, video_seg, audio_seg):
        # video_seg / audio_seg: (start, stop, timestep_row) of the target streams
        shift, scale = self.adaln_proj(t_emb)
        va, vb, vrow = video_seg
        aa, ab, arow = audio_seg
        hv = (self.norm(x[:, va:vb]) * (1.0 + scale[:, vrow, None]) + shift[:, vrow, None]).to(torch.float32)
        ha = (self.norm(x[:, aa:ab]) * (1.0 + scale[:, arow, None]) + shift[:, arow, None]).to(torch.float32)
        return self.video_out(hv), self.audio_out(ha)

# batch-enabled
comfy.ldm.minimax.model.FinalLayer = FinalLayer


def unpack_audio(rows, ch=2):
    b, s, C = rows.shape
    t = s // ch
    return rows.reshape(b, ch, t, C).permute(0, 3, 1, 2)

# batch-enabled
comfy.ldm.minimax.model.unpack_audio = unpack_audio


class PreprocessMediaFileMinimax(PreprocessMediaFile):
    def __init__(self, config):
        train_audio = config['model'].get('train_audio', config.get('train_audio', True))
        super().__init__(config, support_video=True, support_audio=train_audio, framerate=FRAMERATE, audio_sample_rate=32000, round_height=32, round_width=32)

    # No offsets. VAE simply encodes each chunk of 17 frames into 5 latent frames, and then
    # slices off the last 3 latent frames from the full latent. 1 frame is special case:
    # 1 video frame -> 1 latent frame.
    def align_frames(self, frames):
        return max(round_down_to_multiple(frames, 17), 1)


class MinimaxH3Pipeline(ComfyPipeline):
    """MiniMax-H3 video DiT (video + optional audio stream).

    Supports edit (control -> target) training via the standard `control_path` dataset
    mechanism: each example's control image is VAE-encoded at the target's size and packed as a
    reference block between text and target (pinned near the cond timestep), and shown to the
    Qwen3-VL text encoder as a `Picture i:` vision block. Control inputs are single images only
    (no control videos / reference audio in training). Mixing edit and non-edit examples in one
    batch is not supported (their packed sequence layouts differ); train them in separate runs.
    """

    name = 'minimax_h3'
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['DiTBlock', 'RefinerBlock']
    keep_in_high_precision = ['time_embedder', 'audio_patch_proj', 'condition_proj', 'final_layer', 'rope.inv_freq', 'token_refiner', 'video_patch_proj', 'adaln_t_table']
    spatial_compression = 16
    channels = 24
    is_video_vae = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.is_video_vae = True
        self.latent_format = comfy.latent_formats.MiniMaxH3Video()
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        self.framerate = FRAMERATE

        self.cfg = self.model_config.get('cfg', 1.0)
        if self.cfg > 1:
            # Because uncond branch is no_grad() but tensors passed between pipeline parallel layers must require grad.
            assert self.config['pipeline_stages'] == 1, 'CFG training requires pipeline_stages=1'

        # Train video only, skipping audio entirely. Set train_audio = false in the model config to disable audio.
        self.train_audio = self.model_config.get('train_audio', self.config.get('train_audio', True))
        if not self.train_audio and is_main_process():
            print('train_audio=false: training video only, audio will not be extracted, encoded, or trained')

        # combined video and (optional) audio VAE in one object
        def load_fn():
            sd = comfy.utils.load_torch_file(self.model_config['vae'])
            vae = comfy.sd.VAE(sd=sd)
            vae.throw_exception_if_invalid()

            def vae_encode_crop_pixels(self, pixels):
                if not self.crop_input:
                    return pixels

                downscale_ratio = self.spacial_compression_encode()

                dims = pixels.shape[-3:-1]
                for d in range(len(dims)):
                    x = (dims[d] // downscale_ratio) * downscale_ratio
                    x_offset = (dims[d] % downscale_ratio) // 2
                    if x != dims[d]:
                        pixels = pixels.narrow(d + 1, x_offset, x)
                return pixels

            # patch this to handle 5D video tensor (original code expects 4D even for video)
            vae.vae_encode_crop_pixels = types.MethodType(vae_encode_crop_pixels, vae)
            vae_list = [vae]

            # audio VAE (not loaded when train_audio is disabled)
            if self.train_audio:
                sd = comfy.utils.load_torch_file(self.model_config['audio_vae'])
                vae = comfy.sd.VAE(sd=sd)
                vae.throw_exception_if_invalid()
                vae_list.append(vae)

            return vae_list

        self.vae = ModelWrapper(load_fn)

    def load_diffusion_model(self):
        # Model is so big, it's easy to OOM while loading with multiple GPUs.
        with one_at_a_time():
            rank = int(os.environ['LOCAL_RANK'])
            print(f'Loading model on rank {rank}')
            super().load_diffusion_model()

        # Quantized checkpoints embed a per-module comfy_attention.config that
        # selects inference-only kernels (e.g. comfy_kitchen_int8). Those kernels
        # run without autograd, which silently detaches every attention output
        # and freezes all attention LoRA weights. Clear them so attention takes
        # the regular autograd-capable path.
        num_disabled = 0
        disabled_methods = set()
        for module in self.diffusion_model.modules():
            if isinstance(module, ComfyAttention) and module.function is not None:
                disabled_methods.add(module.method)
                module.function = None
                module.method = None
                num_disabled += 1
        if num_disabled > 0:
            print(f'Disabled {num_disabled} inference-only attention kernel(s) ({", ".join(map(str, disabled_methods))}) so attention is trainable')

    # Override to exclude adaln, since full and pruned model have different sizes. Makes LoRA compatible with both.
    def get_target_modules(self, target_model):
        target_modules = set()
        for name, module in target_model.named_modules():
            if module.__class__.__name__ not in self.adapter_target_modules:
                continue
            for full_submodule_name, submodule in module.named_modules(prefix=name):
                if 'adaln' in full_submodule_name:
                    continue
                if isinstance(submodule, nn.Linear):
                    target_modules.add(full_submodule_name)
        return list(target_modules)

    def get_preprocess_media_file_fn(self):
        return PreprocessMediaFileMinimax(self.config)

    def vae_encode(self, img: torch.Tensor, audio: list):
        models = self.vae._model
        if self.train_audio:
            video_vae, audio_vae = models
        else:
            # load_fn always returns a list; train_audio=false has a single video VAE in it
            video_vae, audio_vae = models[0], None
        # move channel dim to end
        # works for both images (b c h w) and video (b c f h w)
        img = img.movedim(1, -1)
        latents = video_vae.encode(img)
        if self.latent_format is not None:
            # some older models do this in prepare_inputs() so it can be None
            latents = self.latent_format.process_in(latents)

        audio_latents = []
        for a in audio:
            if a is not None:
                assert a.shape[0] == 1
                a_latents = audio_vae.encode(a.movedim(1, -1))
            else:
                a_latents = None
            audio_latents.append(a_latents)

        return latents, audio_latents

    def vae_decode(self, latents):
        # override: the base implementation calls self.vae.decode(...), which delegates through
        # the ModelWrapper to the VAE list. Decode always uses the video VAE.
        if self.latent_format is not None:
            latents = self.latent_format.process_out(latents)
        return self.vae._model[0].decode(latents)

    def get_call_vae_fn(self, vae):
        def fn(images: torch.Tensor, control_tensor=None, audio=None):
            if images.shape[2] > 1 and self.train_audio:
                # check videos for missing audio and warn
                missing_audio = sum(1 if a is None else 0 for a in audio)
                if missing_audio > 0:
                    print(f'WARNING: this batch had {missing_audio} videos without audio. The videos could have no audio track, or it could be a bug in the code.')
            images = images.to('cuda', self.dtype)
            latents, audio_latents = self.vae_encode(images, audio)
            result = {'latents': latents, 'audio_latents': audio_latents}
            if control_tensor is not None:
                # edit dataset: the control image is VAE-encoded at the target's size; only
                # single-image controls are supported (control_tensor is (B, C, 1, H, W))
                result['control_latents'] = self.vae_encode(control_tensor.to('cuda', self.dtype), [])[0]
            return result
        return fn

    def load_vision_image(self, path):
        pil_img = Image.open(path)
        if pil_img.mode not in ['RGB', 'RGBA'] and 'transparency' in pil_img.info:
            pil_img = pil_img.convert('RGBA')
        if pil_img.mode == 'RGBA':
            canvas = Image.new('RGBA', pil_img.size, (255, 255, 255))
            canvas.alpha_composite(pil_img)
            pil_img = canvas.convert('RGB')
        else:
            pil_img = pil_img.convert('RGB')
        scale = VISION_SHORT_EDGE / min(pil_img.size)
        if scale != 1.0:
            pil_img = ImageOps.scale(pil_img, scale)
        # comfy's qwen2vl preprocessing expects a [1, H, W, C] float tensor in 0..1
        # (it does its own resize/normalize); a PIL image just crashes it
        arr = torch.from_numpy(np.asarray(pil_img, dtype=np.float32)).div_(255.0)
        return arr.unsqueeze(0)

    def get_call_text_encoder_fn(self, text_encoder):
        def tokenize(text, images):
            kwargs = {'picture_label': PICTURE_LABEL}
            if images is not None:
                kwargs['images'] = images
            return text_encoder.tokenize(text, **kwargs)

        @torch.inference_mode()
        def fn(captions: list, is_video: list, control_files=None):
            # resolve lazily: the text encoder is lazy-loaded and isn't
            # available when this fn is created (only once caching runs)
            images_list = []
            for i in range(len(captions)):
                imgs = None
                if control_files is not None and control_files[i] is not None:
                    cf = control_files[i]
                    if isinstance(cf, str):
                        cf = [cf]  # a single control file per example comes through as a string
                    imgs = [self.load_vision_image(f) for f in cf]
                images_list.append(imgs)

            # NOTE: no padding to a common length here. Each example is encoded
            # on its own, and get_conds pads to the batch max itself. Setting
            # tokenizer.min_length would actively break this: comfy pads every
            # text segment independently (picture label AND caption each padded
            # to min_length), so re-deriving min_length from the padded entries
            # makes the sequence grow exponentially example over example until OOM.

            # Encode one example at a time. The batched path doesn't work here:
            # comfy's embeds_info/vision-token tags only describe the LAST item
            # of a batched encode, and image token expansion can give edit
            # examples different expanded sequence lengths. Each fn output is a
            # list of per-example tensors (embeds (S,C), mask (S,), tags (S,)),
            # which the cache stores as one row per example.
            embeds_list = []
            mask_list = []
            tags_list = []
            have_tags = True
            for text, imgs in zip(captions, images_list):
                tokens = tokenize(text, imgs)
                tokens_dict = {}
                for k, v in tokens.items():
                    if isinstance(v, bool):
                        continue
                    tokens_dict[k] = [v[0]]
                o = text_encoder.encode_from_tokens_scheduled(tokens_dict)
                extra = o[0][1]
                embeds = o[0][0].to(self.dtype)
                if 'attention_mask' in extra:
                    attention_mask = extra['attention_mask']
                else:
                    attention_mask = torch.ones(embeds.shape[:2], dtype=torch.int64, device=embeds.device)
                # to CPU right away: this fn runs per example in the caching
                # subprocess and everything here just gets pickled through the
                # task queue -- keeping GPU references alive per iteration makes
                # the caching allocator's reserved memory creep up example by example
                embeds_list.append(embeds.squeeze(0).cpu())
                mask_list.append(attention_mask.squeeze(0).cpu())
                # vision token tags, used to split the text span into modality runs for AdaLN
                tags = extra.get('minimax_token_tags')
                if tags is None:
                    have_tags = False
                elif have_tags:
                    tags_list.append(tags.cpu())

            result = {'text_embeds_0': embeds_list, 'attention_mask_0': mask_list}
            if have_tags:
                result['text_token_tags_0'] = tags_list
            # sequence lengths vary per example (vision token expansion), so the
            # allocator can't reuse its blocks cleanly -- hand the fragments back
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return result

        return fn

    def to_layers(self):
        diffusion_model = self.diffusion_model
        layers = [InitialLayer(diffusion_model)]
        for i, block in enumerate(diffusion_model.blocks):
            layers.append(TransformerLayer(block, i, self.offloader))
        layers.append(FinalLayer(diffusion_model, self.cfg))
        return layers

    # def to_layers(self):
    #     return [Wrapper(self.diffusion_model)]

    def get_conds(self, inputs):
        text_embeds = inputs['text_embeds_0']
        attention_mask = inputs['attention_mask_0']
        # text embeds are variable length
        max_seq_len = max([e.size(0) for e in text_embeds])
        text_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in text_embeds]
        )
        attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attention_mask]
        )
        assert text_embeds.shape[:2] == attention_mask.shape[:2]
        attention_mask = attention_mask.to(torch.bool)
        text_tags = inputs.get('text_token_tags_0', None)
        if text_tags is not None:
            # The collate fn only stacks features into a single tensor when all examples
            # have the same shape; tags have variable length per example, so with batch
            # size > 1 this arrives as a list of per-example tensors.
            if torch.is_tensor(text_tags):
                text_tags = list(text_tags.unbind(0))
            if len(text_tags) > 0:
                # pad with the plain-text tag (1), not -1: mod_row feeds torch.gather,
                # which rejects negative indices
                text_tags = torch.stack(
                    [torch.cat([u, u.new_full((max_seq_len - u.size(0),), 1, dtype=u.dtype)]) for u in text_tags]
                )
            else:
                text_tags = text_embeds.new_empty((text_embeds.shape[0], 0), dtype=torch.long)
        return text_embeds, attention_mask, text_tags

    def prepare_inputs(self, inputs, timestep_quantile=None):
        latents = inputs['latents'].float()
        mask = inputs['mask']

        bs, c, f, h, w = latents.shape
        device = latents.device

        # edit dataset: control image latents (B, C, 1, h, w), VAE-encoded at the target's size
        control_latents = inputs.get('control_latents', None)
        if control_latents is not None and control_latents.numel() > 0:
            assert control_latents.shape[2] == 1, 'only single-image controls are supported for minimax_h3 edit training'
            assert control_latents.shape[-2:] == (h, w), (
                f'Control latents spatial shape {tuple(control_latents.shape[-2:])} does not match target latents {(h, w)}'
            )
        else:
            control_latents = None

        audio_latents_list = inputs['audio_latents'] if 'audio_latents' in inputs else [None]*bs

        # prepare single global batched audio tensor, some may be None
        # videos are bucketed, so non-None audio should all be same length
        audio_shape = None
        audio_latents = None
        valid_audio = []
        for i, a in enumerate(audio_latents_list):
            if a is not None:
                if audio_shape is None:
                    audio_shape = a.shape
                    audio_latents = torch.empty((bs, *audio_shape[1:]), dtype=a.dtype, device=device)
                assert a.shape == audio_shape
                audio_latents[i, ...] = a
                valid_audio.append(True)
            else:
                valid_audio.append(False)
        valid_audio = torch.tensor(valid_audio, device=device)

        if audio_latents is None:
            audio_latents = torch.empty((bs, 32, 2, 0), dtype=latents.dtype, device=device)

        conds = self.get_conds(inputs)

        if mask is not None:
            mask = mask.unsqueeze(1)  # make mask (bs, 1, img_h, img_w)
            mask = F.interpolate(mask, size=(h, w), mode='nearest-exact')  # resize to latent spatial dimension
            mask = mask.unsqueeze(2)

        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=device))
        else:
            t = dist.sample((bs,)).to(device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        shift = self.model_config.get('shift', None)
        if f == 1:
            shift = self.model_config.get('image_shift', shift)
        if shift:
            t = (t * shift) / (1 + (shift - 1) * t)
        elif self.model_config.get('flux_shift', False):
            mu = get_lin_function(y1=0.5, y2=1.15)((h // 2) * (w // 2))
            t = time_shift(mu, 1.0, t)

        noise = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        noisy_latents = (1 - t_expanded) * latents + t_expanded * noise
        target = noise - latents

        # audio
        audio_noise = torch.randn_like(audio_latents)
        # fixed t -> audio_t mapping, matches the shift used in model code to derive the audio t from video t
        audio_t = time_shift_sigma(t, self.diffusion_model.sigma_shift_video, self.diffusion_model.sigma_shift_audio)
        audio_t_expanded = audio_t.view(-1, 1, 1, 1)
        noisy_audio_latents = (1 - audio_t_expanded) * audio_latents + audio_t_expanded * audio_noise
        audio_target = audio_noise - audio_latents

        if self.cfg > 1:
            tmp = {}
            for k in ('text_embeds_0', 'attention_mask_0'):
                v = self.uncond_dict[k]
                if k == 'attention_mask_0':
                    v = v.to(torch.bool)
                tmp[k] = v.unsqueeze(0).repeat(bs, *([1]*v.ndim))
            unconds = self.get_conds(tmp)[:2]
        else:
            unconds = tuple()

        return (noisy_latents, noisy_audio_latents, valid_audio, control_latents, t, *conds, *unconds), (target, audio_target, mask)

    def get_loss_fn(self):
        @torch.autocast('cuda', enabled=False)
        def single_loss(output, target, mask=None):
            output = output.to(torch.float32)
            target = target.to(output.device, torch.float32)
            if 'huber_delta' in self.config:
                loss = F.huber_loss(output, target, reduction='none', delta=self.config['huber_delta'])
            elif 'smooth_l1_beta' in self.config:
                loss = F.smooth_l1_loss(output, target, reduction='none', beta=self.config['smooth_l1_beta'])
            else:
                loss = F.mse_loss(output, target, reduction='none')
            # empty tensor means no masking
            if mask is not None and mask.numel() > 0:
                mask = mask.to(output.device, torch.float32)
                loss *= mask
            return loss

        def loss_fn(outputs, label):
            output, audio_output = outputs
            target, audio_target, mask = label
            video_loss = single_loss(output, target, mask=mask)
            # audio_target may be padded to match another example's audio length from the same
            # gradient-accumulation group (see MinimaxH3Pipeline.prepare_inputs); audio_output's
            # length is authoritative since the model derives it from this example's own valid_audio flag.
            audio_target = audio_target[..., :audio_output.shape[-1]]
            audio_loss = single_loss(audio_output, audio_target)
            # make each token count the same for loss, regardless of modality
            # TODO: what is the best thing to do here? configurable audio loss scale?
            video_tokens = video_loss.numel()
            audio_tokens = audio_loss.numel()
            total_tokens = video_tokens + audio_tokens
            video_loss = video_loss.mean() * video_tokens / total_tokens
            audio_loss = audio_loss.mean() * audio_tokens / total_tokens
            loss = video_loss
            if audio_tokens > 0:  # avoid NaN for no audio
                loss = loss + audio_loss
            return loss
        return loss_fn

    @torch.no_grad()
    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def sample(self, w=512, h=512, control_latents=None):
        # Overrides the base implementation, whose feature tuple doesn't match this model's
        # layer signature. Optionally accepts VAE-encoded control latents (B, C, 1, h, w) for
        # sampling with edit conditioning.
        lat_h, lat_w = h // self.spatial_compression, w // self.spatial_compression
        x = torch.randn((1, self.channels, 1, lat_h, lat_w), device='cuda')
        audio_x = torch.empty((1, 32, 2, 0), device='cuda')
        valid_audio = torch.tensor([False], device='cuda')
        conds = self.conds
        unconds = getattr(self, 'unconds', None)
        for step in tqdm(self.scheduler.timesteps, desc='Sampling'):
            t = (step / 1000).float().view(1)
            inputs = (x, audio_x, valid_audio, control_latents, t, *conds)
            out = self.pipeline_model(inputs)
            v = (out[0] if isinstance(out, (tuple, list)) else out).float()
            if self.sample_cfg > 1:
                inputs_uncond = (x, audio_x, valid_audio, control_latents, t, *unconds)
                out_uncond = self.pipeline_model(inputs_uncond)
                v_uncond = (out_uncond[0] if isinstance(out_uncond, (tuple, list)) else out_uncond).float()
                v = v_uncond + self.sample_cfg * (v - v_uncond)
            x = self.scheduler.step(v, step, x, return_dict=False)[0]
        vae = self.get_vae()
        if isinstance(vae, nn.Module):
            vae = vae.to('cuda')
        else:
            vae.load_model_if_needed()
        img = self.vae_decode(x)
        if isinstance(vae, nn.Module):
            vae = vae.to('cpu')
        else:
            comfy.model_management.unload_all_models()
        if img.ndim == 5:
            # in case of video VAE
            img = img.squeeze(1)
        return img

    def enable_block_swap(self, blocks_to_swap):
        diffusion_model = self.diffusion_model
        blocks = diffusion_model.blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        diffusion_model.blocks = None
        diffusion_model.to('cuda')
        diffusion_model.blocks = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        if model.use_adaln_curves:
            self.adaln_t_table = model.adaln_t_table
        else:
            self.time_embedder = model.time_embedder
        self.audio_patch_proj = model.audio_patch_proj
        self.video_patch_proj = model.video_patch_proj
        self.condition_proj = model.condition_proj
        self.rope = model.rope
        self.token_refiner = model.token_refiner
        self.model = [model]
        self._cache = {}

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    def get_layout_and_rope(self, text_len, latent_t, lat_h, lat_w, audio_t, has_ref, dtype, device):
        refs = None
        if has_ref:
            # single control image, VAE-encoded at the target's latent size
            refs = [{'kind': 'image', 'latent_h': lat_h, 'latent_w': lat_w}]
        sig = (text_len, latent_t, lat_h, lat_w, audio_t, has_ref, dtype, device)
        layout = self._cache.get(sig)
        if layout is None:
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t, refs=refs)
            rope = rope_rotation_table(self.rope_freqs(layout.position_ids, device), dtype)
            self._cache[sig] = layout
            self._cache[('rope',) + sig] = rope
        return layout, self._cache[('rope',) + sig]

    def make_packed_sequence(self, video_x, audio_x, valid_audio, t, context, context_mask, control_x=None, text_tags=None):
        assert video_x.shape[0] == 1  # needs batch dimension with batch size 1

        if not valid_audio.item():
            audio_x = torch.empty([1, 32, 2, 0], device=video_x.device)

        device = video_x.device
        dtype = context.dtype  # compute dtype

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]
        has_ref = control_x is not None
        layout, rope_freqs = self.get_layout_and_rope(text_len, latent_t, lat_h, lat_w, audio_t, has_ref, dtype, device)

        sigma_v = (t.flatten()[0]).float().clamp(min=1e-6)  # I removed the 1000 from original comfy code since our t is [0, 1]
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, self.sigma_shift_video, self.sigma_shift_audio))

        # distinct timesteps are known analytically: text/target follow the target timestep,
        # conditioning rows pin near 1 (near-clean with a small noise augmentation)
        vis_aug = VISUAL_COND_TIMESTEP
        aud_aug = AUDIO_COND_TIMESTEP
        has_vis_cond = any(k in ("cond", "ref_img") for _, _, k in layout.segments)
        has_aud_cond = any(k == "ref_audio" for _, _, k in layout.segments)
        assert not has_aud_cond, 'audio reference conditioning is not supported in training'
        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "ref_audio": max(t_a, aud_aug)}
        unique_t = sorted({t_v, t_a} | ({seg_t["cond"]} if has_vis_cond else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}

        # per-token AdaLN mod rows (index into the batched AdalnProj output rows). Per-token rows
        # are required for edit batches: the vision-token tag runs in the text span differ per
        # example, so segment lists can't be shared across the batch.
        mod_row = torch.empty(layout.seq_len, dtype=torch.long, device=device)
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                # the text span mixes tags (vision pads carry the video modality), split into tag runs
                tags = text_tags.view(-1).tolist()
                run_start = 0
                for i in range(1, b - a + 1):
                    if i == b - a or tags[i] != tags[run_start]:
                        mod_row[a + run_start:a + i] = row_base + int(tags[run_start])
                        run_start = i
            else:
                mod_row[a:b] = row_base + SEG_TAG[kind]

        # embed
        img_update = layout.img_update.to(device)
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        if has_ref:
            cond_rows = patchify_video(control_x.to(torch.float32), self.patch_size)
            # einsum in patchify_video downcasts under autocast, so match dtypes explicitly
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=video_rows.dtype, device=device)
            all_video_rows[~img_update] = cond_rows.to(video_rows.dtype)
            all_video_rows[img_update] = video_rows
        else:
            all_video_rows = video_rows
        audio_rows = pack_audio(audio_x.to(torch.float32))

        video_embed = self.video_patch_proj(all_video_rows).to(dtype)
        audio_embed = self.audio_patch_proj(audio_rows).to(dtype)

        text_states = context
        if text_states.shape[-1] != self.hidden_size:
            text_states = self.token_refiner(self.condition_proj(text_states), transformer_options={})
        text_states = text_states[0]  # this happens after since token_refiner uses the new batch-enabled Attention

        # segments are contiguous: assemble by slices, embed rows follow segment order
        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        attention_mask = torch.ones((layout.seq_len,), dtype=context_mask.dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
                attention_mask[a:b] = context_mask
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:  # ref_audio / audio
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n

        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            # adaln projections consume interpolated coordinates of the time-embedding curve
            table = comfy.model_management.cast_to(self.adaln_t_table, device=device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)     # t in [0,1] -> fractional grid index, out-of-range t clamps to the curve ends
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)   # lower grid row, max-clamp keeps t=1.0 on the last interval instead of reading past the table
            t_emb = torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))  # blend the two rows by the fractional part
        else:
            t_emb = self.time_embedder(t_vals).to(dtype)

        video_seg = next((a, b, t_row[seg_t["video"]]) for a, b, k in layout.segments if k == "video")
        # image-only batches (no audio latents) have no audio segment in the packed layout;
        # use an empty segment instead of raising StopIteration.
        audio_seg = next(
            ((a, b, t_row[seg_t["audio"]]) for a, b, k in layout.segments if k == "audio"),
            (0, 0, t_row[seg_t["audio"]]),
        )
        # pack these as ints so we can pass as tensor between pipeline parallel layers
        extra_ints = torch.tensor([*video_seg, *audio_seg, latent_t, lat_h, lat_w], dtype=torch.int32, device=device)

        return h, attention_mask, t_emb, mod_row, rope_freqs, extra_ints

    def make_layer_inputs(self, video_x, audio_x, valid_audio, t, context, context_mask, control_x=None, text_tags=None):
        h_list, attention_mask_list, t_emb_list, mod_row_list, extra_ints_list = [], [], [], [], []
        rope_freqs = None
        for i in range(video_x.shape[0]):
            cx = None if control_x is None else control_x[i:i + 1]
            tags = None if text_tags is None or text_tags.numel() == 0 else text_tags[i]
            h, attention_mask, t_emb, mod_row, rope, extra_ints = self.make_packed_sequence(
                video_x[i:i + 1], audio_x[i:i + 1], valid_audio[i:i + 1], t[i:i + 1],
                context[i:i + 1], context_mask[i], cx, tags)
            if rope_freqs is None:
                rope_freqs = rope
            h_list.append(h)
            attention_mask_list.append(attention_mask)
            t_emb_list.append(t_emb)
            mod_row_list.append(mod_row)
            extra_ints_list.append(extra_ints)

        if len({x.shape[0] for x in h_list}) > 1:
            raise RuntimeError(
                'Packed sequence lengths differ across the batch. Mixing edit (control image) and '
                'non-edit examples in one batch is not supported; train datasets with and without '
                'control_path in separate runs.'
            )
        h = torch.stack(h_list, dim=0)
        attention_mask = torch.stack(attention_mask_list, dim=0)[:, None, None, :]  # 4D bool for SDPA
        t_emb = torch.stack(t_emb_list)
        mod_row = torch.stack(mod_row_list)
        # extra_ints stays 1-D (all examples in a batch share the same layout), matching what
        # FinalLayer expects: it slices it directly into segment indices
        extra_ints = torch.stack(extra_ints_list)
        assert (extra_ints == extra_ints[0].unsqueeze(0)).all(), \
            'packed layout differs across the batch; edit and non-edit examples cannot be mixed'
        extra_ints = extra_ints[0]
        outputs = make_contiguous(h, attention_mask, t_emb, mod_row, rope_freqs, extra_ints)
        for item in outputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)
        return outputs

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        video_x, audio_x, valid_audio, control_x, t, *variable = inputs
        if control_x is not None and control_x.numel() == 0:
            control_x = None  # converted from None by split_batch
        has_uncond_branch = False
        text_tags = None
        if len(variable) == 2:
            context, context_mask = variable
        elif len(variable) == 3:
            context, context_mask, text_tags = variable
        elif len(variable) == 4:
            context, context_mask, context_uncond, context_mask_uncond = variable
            has_uncond_branch = True
        elif len(variable) == 5:
            context, context_mask, text_tags, context_uncond, context_mask_uncond = variable
            has_uncond_branch = True
        else:
            raise RuntimeError(f'unexpected number of conditioning tensors: {len(variable)}')
        if text_tags is not None and text_tags.numel() == 0:
            text_tags = None

        outputs = self.make_layer_inputs(video_x, audio_x, valid_audio, t, context, context_mask, control_x, text_tags)
        if has_uncond_branch:
            # the uncond branch drops the control image along with the text; its packed layout
            # (and the layout ints it carries) is computed independently below
            # TODO: what happens if we have gradient on the entire uncond branch?
            with torch.no_grad():
                h_uncond, attention_mask_uncond, _, mod_row_uncond, rope_freqs_uncond, extra_ints_uncond = self.make_layer_inputs(video_x, audio_x, valid_audio, t, context_uncond, context_mask_uncond)
            uncond_tensors = (h_uncond, attention_mask_uncond, mod_row_uncond, rope_freqs_uncond, extra_ints_uncond)
            for x in uncond_tensors:
                x.no_backward = True
            outputs = (*outputs, *uncond_tensors)
        return outputs

class TransformerLayer(nn.Module):
    def __init__(self, layer, block_idx, offloader):
        super().__init__()
        self.layer = layer
        self.block_idx = block_idx
        self.offloader = offloader

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        h, attention_mask, t_emb, mod_row, rope_freqs, extra_ints, *uncond_tensors = inputs

        self.offloader.wait_for_block(self.block_idx)

        h = self.layer(h, t_emb, mod_row, rope_freqs, attention_mask=attention_mask)
        if len(uncond_tensors) > 0:
            h_uncond, attention_mask_uncond, mod_row_uncond, rope_freqs_uncond, extra_ints_uncond = uncond_tensors
            # TODO: in the unsloth checkpointer, it only sees no_backward for all 5 tensors on the very first layer. For all other layers,
            # it's only set on h_uncond. This works, and it avoids saving the one large tensor, but why is it like this?
            if h_uncond is None:
                # Backward pass recomputation, and we didn't save these tensors for backward. But we need same number of return values.
                uncond_tensors = (None,)*len(uncond_tensors)
            else:
                with torch.no_grad():
                    h_uncond = self.layer(h_uncond, t_emb, mod_row_uncond, rope_freqs_uncond, attention_mask=attention_mask_uncond)
                uncond_tensors = (h_uncond, attention_mask_uncond, mod_row_uncond, rope_freqs_uncond, extra_ints_uncond)
                for x in uncond_tensors:
                    x.no_backward = True

        self.offloader.submit_move_blocks_forward(self.block_idx)

        return make_contiguous(h, attention_mask, t_emb, mod_row, rope_freqs, extra_ints, *uncond_tensors)


class FinalLayer(nn.Module):
    def __init__(self, model, cfg):
        super().__init__()
        self.final_layer = model.final_layer
        self.model = [model]
        self.cfg = cfg

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    @torch.compiler.disable
    def forward(self, inputs):
        h, attention_mask, t_emb, mod_segments, rope_freqs, extra_ints, *uncond_tensors = inputs
        video_seg = extra_ints[:3]
        audio_seg = extra_ints[3:6]
        latent_t, lat_h, lat_w = extra_ints[6:]

        v, a = self.final_layer(h, t_emb, video_seg, audio_seg)
        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        audio_out = unpack_audio(a)

        if len(uncond_tensors) > 0:
            assert self.cfg > 1
            h_uncond, attention_mask_uncond, mod_segments_uncond, rope_freqs_uncond, extra_ints_uncond = uncond_tensors
            video_seg = extra_ints_uncond[:3]
            audio_seg = extra_ints_uncond[3:6]
            latent_t, lat_h, lat_w = extra_ints_uncond[6:]
            with torch.no_grad():
                v_uncond, a_uncond = self.final_layer(h_uncond, t_emb, video_seg, audio_seg)
            video_out_uncond = unpatchify_video(v_uncond, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
            audio_out_uncond = unpack_audio(a_uncond)
            # "raw" velocity from guidance-distilled output and own uncond (just rearrange CFG equation)
            video_out = (video_out + (self.cfg-1)*video_out_uncond) / self.cfg
            audio_out = (audio_out + (self.cfg-1)*audio_out_uncond) / self.cfg

        # We don't scale the audio's velocity like in inference, since that is an inference-only
        # hack in order to use a single sampling schedule.
        return -video_out, -audio_out


# class Wrapper(nn.Module):
#     def __init__(self, model):
#         super().__init__()
#         self.model = model

#     def forward(self, inputs):
#         video_x, timestep, context, context_mask = inputs
#         audio_x = torch.empty([1, 32, 2, 0], device=video_x.device)
#         out = self.model((video_x, audio_x), timestep*1000, context=context)
#         return out[0]