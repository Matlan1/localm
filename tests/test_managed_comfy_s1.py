# SPDX-License-Identifier: AGPL-3.0-or-later
"""STAGE S1 (scaffolding) for the localm-managed ComfyUI feature.

Covers the OFF-by-default no-op contract, the coexistence resolver, the
extra_model_paths.yaml generator, and the `localm comfy status/remove` CLI -
all WITHOUT provisioning anything (S1 is scaffolding; S2/S3 provision). The
cardinal rule tested here: with the flag off and nothing installed, ComfyUI
targeting is byte-identical to an install that has never heard of this feature,
and no managed directory is ever created.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import localm.config as cfg
from localm.media import comfy_client
from localm.media import managed_comfy as mc


# --------------------------------------------------------------------------- #
#  Isolation: a throwaway LOCALM_HOME wired through both the lazy home_dir()   #
#  AND the import-frozen config.CONFIG_FILE, so load_config/save_config and    #
#  managed_comfy path resolution agree on the same tmp dir. FLUX_API_URL is    #
#  cleared so the off baseline is deterministic.                               #
# --------------------------------------------------------------------------- #
@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    monkeypatch.delenv("FLUX_API_URL", raising=False)
    return h


def _install_managed(home_dir: Path) -> mc.ManagedComfyPaths:
    """Create the minimal on-disk layout that makes is_managed_comfy_installed()
    true, using the module's OWN path accessors so the test is platform-agnostic
    (venv interpreter path differs on Windows vs POSIX). Includes the completion
    marker: main.py + venv alone means "install still running", not "installed"
    - see is_managed_comfy_installed()'s docstring."""
    from localm.media.managed_comfy_provision import MARKER_FILENAME
    paths = mc.managed_comfy_paths()
    paths.main_py.parent.mkdir(parents=True, exist_ok=True)
    paths.main_py.write_text("# stand-in for ComfyUI main.py\n", encoding="utf-8")
    paths.venv_python.parent.mkdir(parents=True, exist_ok=True)
    paths.venv_python.write_text("", encoding="utf-8")
    (paths.root / MARKER_FILENAME).write_text("{}", encoding="utf-8")
    assert mc.is_managed_comfy_installed()
    return paths


# --------------------------------------------------------------------------- #
#  OFF by default: no-op, byte-identical to today, no dirs created.            #
# --------------------------------------------------------------------------- #

def test_defaults_are_off(home):
    c = cfg.load_config()
    assert c["comfy_target"] == "own"          # prefer own when one exists


def test_off_by_default_is_not_installed(home):
    assert mc.is_managed_comfy_installed() is False
    assert mc.managed_comfy_active() is False


# --------------------------------------------------------------------------- #
#  A still-installing instance must NOT read as installed.                    #
# --------------------------------------------------------------------------- #

def test_main_py_and_venv_alone_are_not_installed(home):
    """The on-disk state right after `git clone` + `python -m venv` (steps 1-2
    of a 7-8 step pipeline) - main.py and the venv interpreter exist, but
    torch/requirements/custom-nodes/the completion marker have not run yet -
    must read as NOT installed. A real install takes minutes past this point,
    during which the Settings pill, `localm comfy status`, and the actual
    Generate-button routing (managed_comfy_active() calls this) would otherwise
    claim the instance is ready and route to it."""
    paths = mc.managed_comfy_paths()
    paths.main_py.parent.mkdir(parents=True, exist_ok=True)
    paths.main_py.write_text("# stand-in for ComfyUI main.py\n", encoding="utf-8")
    paths.venv_python.parent.mkdir(parents=True, exist_ok=True)
    paths.venv_python.write_text("", encoding="utf-8")

    assert mc.is_managed_comfy_installed() is False
    assert mc.managed_comfy_active() is False


def test_installed_flips_true_only_once_the_marker_is_written(home):
    """The other half of the same regression: once the marker DOES land (the
    real pipeline's step 7/8, right after everything else has succeeded),
    installed correctly flips true - the fix does not just make the check
    permanently stricter, it makes it accurate."""
    from localm.media.managed_comfy_provision import MARKER_FILENAME
    paths = mc.managed_comfy_paths()
    paths.main_py.parent.mkdir(parents=True, exist_ok=True)
    paths.main_py.write_text("# stand-in for ComfyUI main.py\n", encoding="utf-8")
    paths.venv_python.parent.mkdir(parents=True, exist_ok=True)
    paths.venv_python.write_text("", encoding="utf-8")
    assert mc.is_managed_comfy_installed() is False

    (paths.root / MARKER_FILENAME).write_text("{}", encoding="utf-8")

    assert mc.is_managed_comfy_installed() is True


def test_off_resolver_returns_users_comfy_exactly(home):
    """With the flag off and nothing installed, the resolver must return the
    user's ComfyUI - identical to default_api_url() today - and NOT the managed
    target."""
    target = mc.resolve_comfy_target()
    assert target.managed is False
    assert target.api_url == comfy_client.default_api_url()
    assert target.api_url == "http://127.0.0.1:8188"     # today's loopback default
    assert target.workdir == cfg.load_config().get("comfy_workdir")  # None here


def test_off_honours_user_config_url(home):
    """The user's comfy_api_url still flows through unchanged when off."""
    cfg.save_config({**cfg.load_config(), "comfy_api_url": "http://127.0.0.1:9191"})
    assert comfy_client.default_api_url() == "http://127.0.0.1:9191"
    assert mc.resolve_comfy_target().api_url == "http://127.0.0.1:9191"
    assert mc.resolve_comfy_target().managed is False


def test_off_does_not_create_managed_dirs(home):
    """A normal target resolution must not materialize any managed directory."""
    _ = mc.resolve_comfy_target()
    _ = comfy_client.default_api_url()
    paths = mc.managed_comfy_paths()
    assert not paths.root.exists()
    assert not paths.models_dir.exists()


# --------------------------------------------------------------------------- #
#  Coexistence routing.                                                       #
# --------------------------------------------------------------------------- #

def test_installed_and_own_targets_managed(home):
    paths = _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    assert mc.managed_comfy_active() is True
    t = mc.resolve_comfy_target()
    assert t.managed is True
    assert t.api_url == mc.managed_comfy_api_url()
    assert t.api_url == mc.MANAGED_COMFY_API_URL
    assert t.workdir == str(paths.root)
    # Every caller of default_api_url() hits the managed instance without
    # touching the launch/spawn path.
    assert comfy_client.default_api_url() == mc.MANAGED_COMFY_API_URL


def test_installed_but_target_user_targets_user(home):
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "user"})
    assert mc.managed_comfy_active() is False
    t = mc.resolve_comfy_target()
    assert t.managed is False
    assert t.api_url == "http://127.0.0.1:8188"
    assert comfy_client.default_api_url() == "http://127.0.0.1:8188"


def test_managed_port_differs_from_user_default(home):
    """Coexistence requires the managed instance on its OWN port, never the
    user's ComfyUI default (8188), or both could not run at once."""
    assert mc.managed_comfy_api_url() != "http://127.0.0.1:8188"


def test_flux_env_still_overrides_when_managed_off(home):
    """With managed inactive and no address in the settings, FLUX_API_URL is used."""
    import os
    os.environ["FLUX_API_URL"] = "http://127.0.0.1:7777"
    try:
        assert comfy_client.default_api_url() == "http://127.0.0.1:7777"
    finally:
        del os.environ["FLUX_API_URL"]


# --------------------------------------------------------------------------- #
#  extra_model_paths.yaml generator.                                          #
# --------------------------------------------------------------------------- #

def test_extra_model_paths_includes_both_dirs(home, tmp_path):
    """With comfy_workdir known, the generated yaml points at BOTH the user's
    existing ComfyUI models dir and the localm-managed models dir."""
    import yaml   # guaranteed present transitively via huggingface-hub (core dep)

    user_comfy = tmp_path / "user-comfy"
    (user_comfy / "models").mkdir(parents=True)
    cfg.save_config({**cfg.load_config(), "comfy_workdir": str(user_comfy)})

    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)   # generator writes into the install dir
    out = mc.write_extra_model_paths()
    assert out == paths.extra_model_paths
    assert out.is_file()

    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    base_paths = {entry["base_path"] for entry in data.values()
                  if isinstance(entry, dict) and "base_path" in entry}
    assert str(paths.models_dir) in base_paths                 # managed models dir
    assert str(user_comfy / "models") in base_paths            # user's models dir


def _comfy_search_paths(yaml_text: str, yaml_dir: Path) -> dict:
    """{folder type: [paths]} the way ComfyUI's utils/extra_config.py resolves
    an extra_model_paths.yaml placed in *yaml_dir*."""
    import os

    import yaml
    out: dict = {}
    for conf in (yaml.safe_load(yaml_text) or {}).values():
        if not conf:
            continue
        conf = dict(conf)
        base = conf.pop("base_path", None)
        if base and not os.path.isabs(base):
            base = os.path.abspath(os.path.join(yaml_dir, base))
        conf.pop("is_default", None)
        for kind, value in conf.items():
            for y in str(value).split("\n"):
                if not y:
                    continue
                full = os.path.join(base, y) if base else (
                    y if os.path.isabs(y) else os.path.abspath(os.path.join(yaml_dir, y)))
                out.setdefault(kind, []).append(os.path.normpath(full))
    return out


def test_the_users_own_extra_model_paths_are_carried_over(home, tmp_path):
    import os
    user_comfy = tmp_path / "user-comfy"
    (user_comfy / "models").mkdir(parents=True)
    shared = tmp_path / "Data" / "Models"
    (user_comfy / "extra_model_paths.yaml").write_text(
        "stability_matrix:\n"
        "  checkpoints: |-\n"
        f"    {(shared / 'StableDiffusion').as_posix()}\n"
        "  vae: |-\n"
        f"    {(shared / 'VAE').as_posix()}\n"
        "  loras: |-\n"
        f"    {(shared / 'Lora').as_posix()}\n"
        f"    {(shared / 'LyCORIS').as_posix()}\n"
        "# a comment between sections\n"
        "relative_one:\n"
        "    base_path: ../more\n"
        "    unet: unet\n"
        "bare_relative:\n"
        "  clip: extra/clip\n", encoding="utf-8")
    cfg.save_config({**cfg.load_config(), "comfy_workdir": str(user_comfy)})
    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    out = mc.write_extra_model_paths()

    got = _comfy_search_paths(out.read_text(encoding="utf-8"), out.parent)
    want = _comfy_search_paths(
        (user_comfy / "extra_model_paths.yaml").read_text(encoding="utf-8"), user_comfy)
    for kind, user_paths in want.items():
        assert set(user_paths) <= set(got[kind]), kind
    assert os.path.normpath(str(shared / "VAE")) in got["vae"]
    assert os.path.normpath(str(tmp_path / "more" / "unet")) in got["unet"]
    assert os.path.normpath(str(user_comfy / "extra" / "clip")) in got["clip"]
    assert os.path.normpath(str(paths.models_dir / "vae")) in got["vae"]


def _write_user_yaml(home, tmp_path, text, *, bom=False):
    user_comfy = tmp_path / "user-comfy"
    (user_comfy / "models").mkdir(parents=True)
    (user_comfy / "extra_model_paths.yaml").write_text(
        ("﻿" if bom else "") + text, encoding="utf-8")
    cfg.save_config({**cfg.load_config(), "comfy_workdir": str(user_comfy)})
    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    out = mc.write_extra_model_paths()
    return user_comfy, out, _comfy_search_paths(out.read_text(encoding="utf-8"), out.parent)


def test_a_user_section_named_comfyui_does_not_replace_the_models_folder(home, tmp_path):
    import os
    user_comfy, _out, got = _write_user_yaml(
        home, tmp_path, "comfyui:\n  base_path: other\n  vae: vae\n")
    assert os.path.normpath(str(user_comfy / "models" / "vae")) in got["vae"]
    assert os.path.normpath(str(user_comfy / "other" / "vae")) in got["vae"]


def test_copied_sections_never_carry_custom_nodes(home, tmp_path):
    import os
    user_comfy, out, got = _write_user_yaml(
        home, tmp_path,
        "mine:\n  base_path: shared\n  custom_nodes: |-\n    nodes_a\n    nodes_b\n"
        "  vae: vae\n  custom_nodes_extra: keep\n")
    assert "custom_nodes" not in got
    assert os.path.normpath(str(user_comfy / "shared" / "vae")) in got["vae"]
    assert os.path.normpath(str(user_comfy / "shared" / "keep")) in got["custom_nodes_extra"]


@pytest.mark.parametrize("base", ["models~old", "100%models", "rel # a comment"])
def test_a_relative_base_path_with_special_characters_stays_under_the_workdir(
        home, tmp_path, base):
    import os
    user_comfy, _out, got = _write_user_yaml(
        home, tmp_path, f"mine:\n  base_path: {base}\n  vae: vae\n")
    want = base.split(" #")[0]
    assert got["vae"][-1] == os.path.normpath(str(user_comfy / want / "vae"))


def test_an_env_var_base_path_that_expands_to_a_relative_path_stays_under_the_workdir(
        home, tmp_path, monkeypatch):
    import os
    monkeypatch.setenv("C15_REL_MODELS", "relmodels")
    user_comfy, _out, got = _write_user_yaml(
        home, tmp_path, "mine:\n  base_path: $C15_REL_MODELS/m\n  vae: vae\n")
    assert got["vae"][-1] == os.path.normpath(str(user_comfy / "relmodels" / "m" / "vae"))


def test_a_user_extra_model_paths_with_a_bom_is_copied(home, tmp_path):
    import os
    user_comfy, _out, got = _write_user_yaml(
        home, tmp_path, "mine:\n  base_path: shared\n  vae: vae\n", bom=True)
    assert os.path.normpath(str(user_comfy / "shared" / "vae")) in got["vae"]


@pytest.mark.parametrize("text", [
    "mine:\n  'base_path': sub\n  vae: vae\n",
    "mine:\n  base_path: sub\n    more\n  vae: vae\n",
])
def test_a_base_path_the_copier_cannot_read_skips_the_file(home, tmp_path, text):
    import yaml
    _user, out, _got = _write_user_yaml(home, tmp_path, text)
    assert set(yaml.safe_load(out.read_text(encoding="utf-8"))) == {
        "localm_managed", "user_comfyui"}


def test_an_unsupported_user_extra_model_paths_is_not_copied(home, tmp_path, caplog):
    import yaml
    user_comfy = tmp_path / "user-comfy"
    (user_comfy / "models").mkdir(parents=True)
    (user_comfy / "extra_model_paths.yaml").write_text(
        "odd:\n  base_path: |-\n    /somewhere\n  vae: vae\n", encoding="utf-8")
    cfg.save_config({**cfg.load_config(), "comfy_workdir": str(user_comfy)})
    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    with caplog.at_level("WARNING"):
        out = mc.write_extra_model_paths()
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert set(data) == {"localm_managed", "user_comfyui"}
    assert "not shared" in caplog.text


def test_extra_model_paths_managed_only_without_workdir(home):
    """No comfy_workdir -> only the managed models dir is referenced (fresh path)."""
    import yaml

    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    out = mc.write_extra_model_paths()
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    base_paths = {entry["base_path"] for entry in data.values()
                  if isinstance(entry, dict) and "base_path" in entry}
    assert str(paths.models_dir) in base_paths
    # the only base_path is the managed one (no user entry)
    assert base_paths == {str(paths.models_dir)}


# --------------------------------------------------------------------------- #
#  CLI: localm comfy status / remove                                          #
# --------------------------------------------------------------------------- #

def test_cli_status_not_set_up(cli_runner):
    from localm.cli import main
    res = cli_runner.invoke(main, ["comfy", "status"])
    assert res.exit_code == 0, res.output
    low = res.output.lower()
    assert "not set up" in low or "not installed" in low
    assert "target" in low            # reports the current target


def test_cli_status_reports_managed_when_installed(cli_runner, monkeypatch):
    import localm.config as cfg2
    from localm.cli import main
    _install_managed(cfg2.home_dir())
    cfg2.save_config({**cfg2.load_config(), "comfy_target": "own"})
    res = cli_runner.invoke(main, ["comfy", "status"])
    assert res.exit_code == 0, res.output
    assert mc.MANAGED_COMFY_API_URL in res.output


def test_cli_remove_deletes_only_managed_dir(cli_runner):
    """remove deletes <HOME>/comfyui and NEVER touches the user's comfy_workdir."""
    import localm.config as cfg2
    from localm.cli import main

    # A user ComfyUI folder that must be left completely alone.
    user_comfy = cfg2.home_dir().parent / "user-comfy"
    (user_comfy / "models").mkdir(parents=True)
    (user_comfy / "main.py").write_text("# user's own ComfyUI\n", encoding="utf-8")
    cfg2.save_config({**cfg2.load_config(), "comfy_workdir": str(user_comfy)})

    paths = _install_managed(cfg2.home_dir())
    assert paths.root.exists()

    res = cli_runner.invoke(main, ["comfy", "remove", "--yes"])
    assert res.exit_code == 0, res.output
    assert not paths.root.exists()                 # managed install gone
    assert user_comfy.exists()                     # user's ComfyUI untouched
    assert (user_comfy / "main.py").is_file()


def test_cli_remove_nothing_installed(cli_runner):
    from localm.cli import main
    res = cli_runner.invoke(main, ["comfy", "remove", "--yes"])
    assert res.exit_code == 0, res.output
    assert "nothing" in res.output.lower() or "not" in res.output.lower()


def test_cli_setup_is_honest_on_failure(cli_runner, monkeypatch):
    """`localm comfy setup` is a REAL feature (S2 copy + S3 fresh), not a facade.
    It is also HONEST about failure: when provisioning fails it exits non-zero and
    leaves nothing installed. The heavy provisioning is mocked so the test stays
    inert (no multi-GB clone / torch download)."""
    from localm.cli import main
    from localm.media import managed_comfy_fresh as fresh
    from localm.media import managed_comfy_provision as prov
    # No user ComfyUI (throwaway home) -> the fresh path; mock it to a clean failure.
    monkeypatch.setattr(fresh, "provision_fresh",
                        lambda **kw: prov.ProvisionResult(
                            ok=False, status="error", message="clone failed (mocked)"))
    res = cli_runner.invoke(main, ["comfy", "setup"])
    assert res.exit_code != 0
    assert "failed" in res.output.lower()
    assert not mc.is_managed_comfy_installed()


def test_cli_remove_refuses_while_another_process_holds_the_lock(cli_runner):
    """`localm comfy remove --yes` while an update holds the managed-checkout lock:
    exits non-zero, says so, deletes nothing."""
    from filelock import FileLock

    import localm.config as cfg2
    from localm.cli import main

    paths = _install_managed(cfg2.home_dir())
    lock = mc._update_lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)

    with FileLock(str(lock.parent / (lock.name.removesuffix(".lock") + ".flock")), timeout=0):
        res = cli_runner.invoke(main, ["comfy", "remove", "--yes"])
    assert paths.root.exists(), "the CLI deleted the tree under a live lock holder"
    assert res.exit_code != 0, res.output
    assert "already running" in res.output, res.output



def test_why_the_users_extra_model_paths_were_not_copied_is_returned(home, tmp_path):
    user_comfy = tmp_path / "user-comfy"
    (user_comfy / "models").mkdir(parents=True)
    (user_comfy / "extra_model_paths.yaml").write_text(
        "odd:\n\tbase_path: /somewhere\n", encoding="utf-8")
    cfg.save_config({**cfg.load_config(), "comfy_workdir": str(user_comfy)})
    mc.managed_comfy_paths().root.mkdir(parents=True, exist_ok=True)
    problems: list = []
    mc.write_extra_model_paths(problems=problems)
    assert len(problems) == 1
    assert "tab indentation" in problems[0] and "extra_model_paths.yaml" in problems[0]
    (user_comfy / "extra_model_paths.yaml").write_text(
        "mine:\n  base_path: /models\n  vae: vae\n", encoding="utf-8")
    clean: list = []
    mc.write_extra_model_paths(problems=clean)
    assert clean == []


# --------------------------------------------------------------------------- #
#  Registered models reach the managed ComfyUI's extra_model_paths.yaml       #
# --------------------------------------------------------------------------- #

def _st(path: Path, names) -> Path:
    import json
    import struct
    header = {n: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for n in names}
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00\x00")
    return path


def _registered_yaml():
    import yaml
    return yaml.safe_load(mc.render_extra_model_paths()) or {}


def _register(entries: dict) -> None:
    cfg.save_registry({name: {"path": str(path), "model_type": mtype}
                       for name, (path, mtype) in entries.items()})


def test_registered_unet_and_vae_appear_under_their_comfyui_types(home, tmp_path):
    unet = tmp_path / "central" / "unets" / "flux1-dev-Q8_0.gguf"
    unet.parent.mkdir(parents=True)
    unet.write_bytes(b"GGUF" + b"\x00" * 64)
    vae = _st(tmp_path / "central" / "vaes" / "ae.safetensors", ["decoder.conv_in.weight"])
    _register({"flux1-dev-Q8_0": (unet, "diffusion-unet"), "ae": (vae, "vae")})
    section = _registered_yaml()[mc.REGISTERED_SECTION]
    assert "base_path" not in section
    assert section["diffusion_models"].split("\n") == [str(unet.parent)]
    assert section["vae"].split("\n") == [str(vae.parent)]


def test_a_removed_model_disappears_and_an_unregistered_folder_never_appears(home, tmp_path):
    a = _st(tmp_path / "one" / "a.safetensors", ["decoder.conv_in.weight"])
    b = _st(tmp_path / "two" / "b.safetensors", ["decoder.conv_in.weight"])
    stray = _st(tmp_path / "stray" / "c.safetensors", ["decoder.conv_in.weight"])
    _register({"a": (a, "vae"), "b": (b, "vae")})
    assert _registered_yaml()[mc.REGISTERED_SECTION]["vae"].split("\n") == sorted(
        [str(a.parent), str(b.parent)])
    _register({"a": (a, "vae")})
    text = mc.render_extra_model_paths()
    assert str(b.parent) not in text and str(stray.parent) not in text
    assert _registered_yaml()[mc.REGISTERED_SECTION]["vae"] == str(a.parent)


def test_only_comfyui_loadable_files_are_listed(home, tmp_path):
    chat_lora = tmp_path / "adapters" / "chat-lora.gguf"
    chat_lora.parent.mkdir(parents=True)
    chat_lora.write_bytes(b"GGUF")
    llm = tmp_path / "llms" / "chat.gguf"
    llm.parent.mkdir(parents=True)
    llm.write_bytes(b"GGUF")
    folder_model = tmp_path / "hf" / "pipeline"
    folder_model.mkdir(parents=True)
    _register({"chat-lora": (chat_lora, "lora"), "chat": (llm, "llm"),
               "pipe": (folder_model, "diffusion-unet"),
               "gone": (tmp_path / "missing" / "x.safetensors", "vae"),
               "remote": (Path("\\\\192.0.2.1\\share\\v.safetensors"), "vae")})
    assert mc.REGISTERED_SECTION not in _registered_yaml()


def test_a_full_checkpoint_is_listed_under_checkpoints(home, tmp_path):
    ckpt = _st(tmp_path / "ckpts" / "sd15.safetensors",
               ["model.diffusion_model.input_blocks.0.0.weight",
                "first_stage_model.decoder.conv_in.weight",
                "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"])
    _register({"sd15": (ckpt, "diffusion-unet")})
    section = _registered_yaml()[mc.REGISTERED_SECTION]
    assert section == {"checkpoints": str(ckpt.parent)}


def test_the_type_folders_match_the_comfyui_folder_mapping():
    from localm.model_manager.comfy_resolve import _FOLDER_MODEL_TYPES
    for model_type, folder in mc.REGISTERED_TYPE_FOLDERS.items():
        assert _FOLDER_MODEL_TYPES[folder] == model_type
    assert _FOLDER_MODEL_TYPES["checkpoints"] == "diffusion-unet"


def test_a_hand_added_section_survives_a_rewrite(home, tmp_path):
    import yaml
    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    out = mc.write_extra_model_paths()
    out.write_text(out.read_text(encoding="utf-8")
                   + "\nmy_nas:\n  base_path: 'N:/models'\n  loras: loras\n",
                   encoding="utf-8")
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    for _ in range(2):
        mc.write_extra_model_paths()
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["my_nas"] == {"base_path": "N:/models", "loras": "loras"}
    assert data[mc.REGISTERED_SECTION] == {"vae": str(vae.parent)}
    assert out.read_text(encoding="utf-8").count("my_nas:") == 1


def test_refresh_says_when_the_registered_folders_changed(home, tmp_path):
    paths = mc.managed_comfy_paths()
    paths.root.mkdir(parents=True, exist_ok=True)
    mc.write_extra_model_paths()
    assert mc.refresh_extra_model_paths() == (False, [])
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    assert mc.refresh_extra_model_paths() == (True, [])
    assert str(vae.parent) in paths.extra_model_paths.read_text(encoding="utf-8")
    assert mc.refresh_extra_model_paths() == (False, [])


def test_a_launch_of_the_managed_comfyui_writes_the_registered_folders_first(
        home, tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    paths = _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    seen = {}

    def fake_popen(argv, **kw):
        seen["yaml"] = paths.extra_model_paths.read_text(encoding="utf-8")
        proc = MagicMock()
        proc.poll.return_value = 1
        proc.returncode = 1
        return proc
    monkeypatch.setattr(comfy_client, "_comfy_alive", lambda *a, **k: False)
    monkeypatch.setattr(comfy_client, "comfy_port_holder", lambda url: None)
    from tests._popen_scope import ignore_background_threads
    monkeypatch.setattr("subprocess.Popen", ignore_background_threads(fake_popen))
    comfy_client.ensure_comfy(mc.managed_comfy_api_url(), wait_seconds=30)
    assert str(vae.parent) in seen["yaml"]


def test_a_running_managed_comfyui_says_a_restart_lists_new_models(home, tmp_path,
                                                                   monkeypatch):
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    url = mc.managed_comfy_api_url()
    mc.write_extra_model_paths()
    monkeypatch.setitem(comfy_client._launched_model_folders, url,
                        mc.registered_folders_in_file())
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u=None: 4242)
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda u=None: True)
    assert comfy_client.ensure_comfy(url) == (True, "ComfyUI is running.")
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    for _ in range(2):
        ok, msg = comfy_client.ensure_comfy(url)
        assert ok and msg.endswith(comfy_client.STALE_MODEL_FOLDERS)


def test_a_download_into_comfyui_models_needs_no_restart_and_no_second_entry(
        home, tmp_path, monkeypatch):
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    url = mc.managed_comfy_api_url()
    mc.write_extra_model_paths()
    monkeypatch.setitem(comfy_client._launched_model_folders, url,
                        mc.registered_folders_in_file())
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u=None: 4242)
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda u=None: True)
    models = home / "comfyui-models"
    vae = _st(models / "vae" / "a.safetensors", ["decoder.conv_in.weight"])
    nested = _st(models / "vae" / "sub" / "b.safetensors", ["decoder.conv_in.weight"])
    _register({"a": (vae, "vae"), "b": (nested, "vae")})
    for _ in range(2):
        assert comfy_client.ensure_comfy(url) == (True, "ComfyUI is running.")
    assert _registered_yaml()[mc.REGISTERED_SECTION] == {"vae": str(nested.parent)}

    # In the folder of another type its loader would not find it: that one is named.
    other = _st(models / "checkpoints" / "c.safetensors", ["decoder.conv_in.weight"])
    _register({"a": (vae, "vae"), "b": (nested, "vae"), "c": (other, "vae")})
    assert comfy_client.ensure_comfy(url)[1].endswith(comfy_client.STALE_MODEL_FOLDERS)
    assert str(other.parent) in _registered_yaml()[mc.REGISTERED_SECTION]["vae"].splitlines()


def test_a_managed_comfyui_another_process_started_says_so_on_every_job(
        home, tmp_path, monkeypatch):
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    url = mc.managed_comfy_api_url()
    mc.write_extra_model_paths()
    listener = {"pid": 111}
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u=None: None)
    monkeypatch.setattr(comfy_client, "comfy_port_holder",
                        lambda u, timeout=1.0: {"port": 1, "pid": listener["pid"],
                                                "name": "python", "localm_launched": False})
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda u=None: True)
    assert comfy_client.ensure_comfy(url) == (True, "ComfyUI is running.")
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    for _ in range(3):
        ok, msg = comfy_client.ensure_comfy(url)
        assert ok and msg.endswith(comfy_client.STALE_MODEL_FOLDERS)
    listener["pid"] = 222
    assert comfy_client.ensure_comfy(url) == (True, "ComfyUI is running.")


def _running_elsewhere(monkeypatch, pid, started_at):
    monkeypatch.setattr(comfy_client, "spawned_pid", lambda u=None: None)
    monkeypatch.setattr(comfy_client, "comfy_port_holder",
                        lambda u, timeout=1.0: {"port": 1, "pid": pid(),
                                                "name": "python", "localm_launched": False})
    monkeypatch.setattr(comfy_client, "_process_start_time", lambda p: started_at)
    monkeypatch.setattr(comfy_client, "is_comfy_confirmed", lambda u=None: True)


def test_the_restart_note_reads_the_folders_another_process_launched_with(
        home, tmp_path, monkeypatch):
    import time as _time
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    url = mc.managed_comfy_api_url()
    paths = mc.managed_comfy_paths()
    mc.write_extra_model_paths()
    comfy_client._write_launch_record(paths.extra_model_paths,
                                      mc.registered_folders_in_file())
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    assert mc.refresh_extra_model_paths() == (True, [])
    _running_elsewhere(monkeypatch, lambda: 333, _time.time() + 60)
    for _ in range(2):
        ok, msg = comfy_client.ensure_comfy(url)
        assert ok and msg.endswith(comfy_client.STALE_MODEL_FOLDERS)


def test_a_listener_started_before_the_launch_record_does_not_use_it(
        home, tmp_path, monkeypatch):
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    url = mc.managed_comfy_api_url()
    paths = mc.managed_comfy_paths()
    mc.write_extra_model_paths()
    comfy_client._write_launch_record(paths.extra_model_paths, ["stale"])
    _running_elsewhere(monkeypatch, lambda: 333, 0.0)
    assert comfy_client.ensure_comfy(url) == (True, "ComfyUI is running.")


def test_a_listener_pid_read_late_keeps_the_first_record(home, tmp_path, monkeypatch):
    _install_managed(home)
    cfg.save_config({**cfg.load_config(), "comfy_target": "own"})
    url = mc.managed_comfy_api_url()
    mc.write_extra_model_paths()
    listener = {"pid": None}
    _running_elsewhere(monkeypatch, lambda: listener["pid"], None)
    assert comfy_client.ensure_comfy(url) == (True, "ComfyUI is running.")
    vae = _st(tmp_path / "v" / "vae.safetensors", ["decoder.conv_in.weight"])
    _register({"vae": (vae, "vae")})
    assert comfy_client.ensure_comfy(url)[1].endswith(comfy_client.STALE_MODEL_FOLDERS)
    listener["pid"] = 444
    assert comfy_client.ensure_comfy(url)[1].endswith(comfy_client.STALE_MODEL_FOLDERS)
