# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every option key localm sets (``_binding.KEYS``) against a frozen copy of
stable-diffusion.cpp's own registration of it at the pinned commit
(``src/api/options.cpp``): the setter type and the option objects it applies
to. The fake library is built from ``KEYS`` itself, so only this table notices
a key whose type or purpose drifted from upstream."""

from __future__ import annotations

from localm.media.sdcpp import _binding as b
from localm.media.sdcpp import pins

UPSTREAM_COMMIT = "c48ce0100162b7ee95638844b5d21602b5f7f4fc"

# key -> (setter type, option objects it applies to), read from options.cpp at
# UPSTREAM_COMMIT.
UPSTREAM_KEYS = {
    'auto_fit': ('bool', ('ctx',)),
    'backend': ('string', ('ctx', 'upscaler')),
    'batch_count': ('int', ('img',)),
    'batched_cfg': ('bool', ('ctx',)),
    'clip_g_path': ('string', ('ctx',)),
    'clip_l_path': ('string', ('ctx',)),
    'clip_skip': ('int', ('img', 'vid')),
    'clip_vision_path': ('string', ('ctx',)),
    'control_image': ('tensor', ('img',)),
    'control_net_path': ('string', ('ctx',)),
    'control_strength': ('float', ('img',)),
    'diffusion_conv_direct': ('bool', ('ctx',)),
    'diffusion_flash_attn': ('bool', ('ctx',)),
    'diffusion_model_path': ('string', ('ctx',)),
    'embeddings': ('embeddings', ('ctx',)),
    'enable_mmap': ('bool', ('ctx',)),
    'end_image': ('tensor', ('vid',)),
    'flash_attn': ('bool', ('ctx',)),
    'flash_attn_mode': ('string', ('ctx',)),
    'force_sdxl_vae_conv_scale': ('bool', ('ctx',)),
    'fps': ('int', ('vid',)),
    'height': ('int', ('img', 'vid')),
    'high_noise_diffusion_model_path': ('string', ('ctx',)),
    'hires.denoising_strength': ('float', ('img', 'vid')),
    'hires.enabled': ('bool', ('img', 'vid')),
    'hires.model_path': ('string', ('img', 'vid')),
    'hires.scale': ('float', ('img', 'vid')),
    'hires.steps': ('int', ('img', 'vid')),
    'hires.upscale_tile_size': ('int', ('img', 'vid')),
    'hires.upscaler': ('string', ('img', 'vid')),
    'image': ('tensor', ('upscale',)),
    'init_image': ('tensor', ('img', 'vid')),
    'llm_path': ('string', ('ctx',)),
    'llm_vision_path': ('string', ('ctx',)),
    'loras': ('loras', ('img', 'vid')),
    'mask_image': ('tensor', ('img',)),
    'max_vram': ('string', ('ctx',)),
    'model_path': ('string', ('ctx', 'upscaler')),
    'moe_boundary': ('float', ('vid',)),
    'n_threads': ('int', ('ctx', 'upscaler')),
    'negative_prompt': ('string', ('img', 'vid')),
    'params_backend': ('string', ('ctx', 'upscaler')),
    'prompt': ('string', ('img', 'vid')),
    'ref_images': ('tensors', ('img', 'vid')),
    'sample.flow_shift': ('float', ('img', 'vid')),
    'sample.guidance.distilled_guidance': ('float', ('img', 'vid')),
    'sample.guidance.txt_cfg': ('float', ('img', 'vid')),
    'sample.method': ('string', ('img', 'vid')),
    'sample.scheduler': ('string', ('img', 'vid')),
    'sample.steps': ('int', ('img', 'vid')),
    'seed': ('int', ('img', 'vid')),
    'strength': ('float', ('img', 'vid')),
    't5xxl_path': ('string', ('ctx',)),
    'taesd_path': ('string', ('ctx',)),
    'tile_size': ('int', ('upscaler',)),
    'tokenizer': ('string', ('ctx',)),
    'vae_conv_direct': ('bool', ('ctx',)),
    'vae_path': ('string', ('ctx',)),
    'vae_tiling.enabled': ('bool', ('img', 'vid')),
    'vae_tiling.tile_size_h': ('int', ('img', 'vid')),
    'vae_tiling.tile_size_w': ('int', ('img', 'vid')),
    'video_frames': ('int', ('vid',)),
    'width': ('int', ('img', 'vid')),
}


def test_the_frozen_table_is_for_the_pinned_commit():
    assert pins.COMMIT == UPSTREAM_COMMIT


def test_every_key_localm_sets_is_registered_upstream_with_its_type():
    assert set(b.KEYS) <= set(UPSTREAM_KEYS)
    wrong = {k: (kind, UPSTREAM_KEYS[k][0]) for k, (kind, _p) in b.KEYS.items()
             if kind != UPSTREAM_KEYS[k][0]}
    assert wrong == {}


def test_every_key_is_set_only_on_option_objects_upstream_applies_it_to():
    wrong = {k: (purposes, UPSTREAM_KEYS[k][1]) for k, (_kind, purposes) in b.KEYS.items()
             if not set(purposes) <= set(UPSTREAM_KEYS[k][1])}
    assert wrong == {}
