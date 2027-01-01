"""Install a self-contained pcbnew action without importing KiCad in the CLI."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def install(directory: Path, *, update: bool = False) -> Path:
    """Install only the action files into a user-selected KiCad plugins folder."""
    target = Path(directory).expanduser() / "ddr_router_action"
    if target.is_symlink() or (target.exists() and not update):
        raise FileExistsError(f"{target} already exists. Specify --update to refresh the plugin.")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("__init__.py", "runtime.json"):
        if (target / name).is_symlink():
            raise FileExistsError(f"Refusing to replace a symbolic link at {target / name}")
    # Preserve the virtual environment path. Resolving its symlink would
    # select the base interpreter, which lacks the installed router.
    runtime = {"python": str(Path(sys.executable).absolute())}
    (target / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("action.py"), target / "__init__.py")
    return target
