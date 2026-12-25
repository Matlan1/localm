# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fast picture models get few steps without CFG and full ones many steps with CFG: by the
tensors of the file, else by the name its maker gives it. Any other name changes nothing."""

import pytest

from localm.media.sdcpp import families, pairing
from tests.test_sdcpp_families import SD3, SDXL_UNET, _register, write_safetensors

P = "model.diffusion_model."
KLEIN = {P + "double_stream_modulation_img.lin.weight": (18432, 3072)}
FLUX2_DEV = dict(KLEIN, **{P + "guidance_in.in_layer.weight": (6144, 256)})
ZIMAGE = {P + "cap_embedder.0.weight": (2560,), P + "layers.0.adaLN_modulation.1.weight": (15360, 256)}
ERNIE = {P + "layers.0.adaLN_sa_ln.weight": (4096,)}

ROWS = [
    # shapes, file name, (steps, CFG, side), by the name
    (KLEIN, "flux-2-klein-9b-Q4_K_S", (4, 1.0, 1024), False),
    (KLEIN, "my-klein-mix", (4, 1.0, 1024), False),
    (KLEIN, "flux-2-klein-base-4b-fp8", (50, 4.0, 1024), True),
    (KLEIN, "flux-2-klein-9b-base", (50, 4.0, 1024), True),
    (FLUX2_DEV, "flux2-dev-Q4_K_M", (28, 1.0, 1024), False),
    (ERNIE, "ernie-image-Q4_K_M", (20, 4.0, 1024), False),
    (ERNIE, "ernie-image-turbo-fp8", (8, 1.0, 1024), True),
    (SD3, "sd3.5_large_turbo-q4_0", (4, 1.0, 1024), True),
    (SD3, "sd3.5_large-q4_0", (28, 4.5, 1024), False),
    (SDXL_UNET, "sd_xl_turbo_1.0_fp16", (4, 1.0, 512), True),
    (SDXL_UNET, "sdxl_turbo-q4_0", (4, 1.0, 512), True),
    (SDXL_UNET, "DreamShaperXL_Turbo_v2", (25, 6.0, 1024), False),
    (SDXL_UNET, "sd_xl_base_1.0_Q5_K_S", (25, 6.0, 1024), False),
    (SDXL_UNET, "sdxl_lightning_4step.q8_0", (4, 1.0, 1024), True),
    (SDXL_UNET, "NatViS_v2.5_Lightning_8step.fp16", (8, 1.0, 1024), True),
    (SDXL_UNET, "Hyper-SDXL-1step-Unet-Comfyui.fp16", (1, 1.0, 1024), True),
    (SDXL_UNET, "hyper-sd-8steps-cfg-q8_0", (8, 6.0, 1024), True),
    (SDXL_UNET, "photo_100steps_lightning", (25, 6.0, 1024), False),
    (SDXL_UNET, "my_4step_mix", (25, 6.0, 1024), False),
]


@pytest.mark.parametrize("shapes,name,values,by_name", ROWS, ids=[r[1] for r in ROWS])
def test_the_values_of_a_file(tmp_path, shapes, name, values, by_name):
    info = families.inspect_file(write_safetensors(tmp_path / "m.safetensors", shapes))
    d = families.defaults_for(info, names=("diffusion_pytorch_model", name))
    assert (d.steps, d.cfg_scale, d.width) == values and d.by_name is by_name


@pytest.mark.parametrize("name,full", [
    ("z_image_bf16", True), ("z_image_int8_convrot", True), ("z_image_nvfp4", True), ("Z-Image-UD-Q4_K_M", True),
    ("Z-Image-Q4_K_M", True), ("z-image-base-fp8_e4m3fn", True), ("z_image_pruned_fp16", True),
    ("z_image_turbo_bf16", False), ("z-image-turbo-Q3_K_M", False),
    ("z_image_mystyle_v2", False), ("realistic_zimage", False)])
def test_only_the_plain_z_image_is_a_full_model(name, full):
    d = families.defaults_for(families.FileInfo("diffusion", "z-image"), names=(name,))
    assert (d.steps, d.cfg_scale) == ((28, 4.0) if full else (9, 1.0))


def test_the_page_and_the_job_use_the_same_values(tmp_path):
    from localm.plugins.builtin.image.backends import native
    model = write_safetensors(tmp_path / "ernie-image-turbo.safetensors", ERNIE)
    parts = {k: write_safetensors(tmp_path / f"{k}.safetensors", {"x": (1,)}) for k in ("llm", "vae")}
    _register("fast-picture", model, "diffusion-unet")
    blk = {"model": "fast-picture", **{k: str(v) for k, v in parts.items()}}
    job = native.resolve_models({"native": blk})["defaults"]
    page = pairing.preview("image", "fast-picture")["defaults"]
    assert page == job.shown() == {"steps": 8, "cfg_scale": 1.0, "width": 1024, "height": 1024}
