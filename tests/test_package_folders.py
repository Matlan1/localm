# SPDX-License-Identifier: AGPL-3.0-or-later
"""Who in localm looks for installed packages as folders instead of importing them. In the
environment an update tries a version in, most packages are only reached through a ``.pth``
file, so such a search finds nothing there unless it follows that file."""

import ast
from pathlib import Path

import localm

#: Who asks for the folders of this interpreter instead of importing, and why the environment
#: of an update is no trouble there: only rocm_paths follows its ``.pth`` file.
_FOLDERS_OF_THIS_INTERPRETER = {
    "rocm_paths.py": "takes every folder Python imports from",
    "hwdetect.py": "installed_torch: the update names the environment it asks about",
    "updater_parts.py": "the environment to repair, never that of an update",
    "applaunch.py": "LocaLM.exe, never started by an update's preparation",
    "cli/plugins.py": "a command of the person",
    "updater.py": "whether localm itself was installed by pip",
    "install_manifest.py": "what an uninstall may not delete",
    "start_repair.py": "whether this Python is the install's own; looks for no package",
    "_mp_spawn.py": "worker processes; takes sys.path of the one that starts them",
    "plugins/builtin/exllama/envsetup.py": "the folder of Python's headers, which holds no packages"}


def test_no_other_part_looks_for_packages_as_folders():
    package = Path(localm.__file__).parent
    found = set()
    for path in package.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and (
                    node.attr in ("getsitepackages", "getusersitepackages")
                    or ast.unparse(node) in ("sys.prefix", "sysconfig.get_paths", "sysconfig.get_path")):
                found.add(path.relative_to(package).as_posix())
    assert found == set(_FOLDERS_OF_THIS_INTERPRETER)
