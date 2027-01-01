"""Build and atomically publish cached C++17 executables and libraries."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _vcvars() -> Path | None:
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "64"
    for root in ("ProgramFiles", "ProgramFiles(x86)"):
        if root not in os.environ:
            continue
        base = Path(os.environ[root]) / "Microsoft Visual Studio"
        for version in ("18", "2022", "2019"):
            for edition in ("Community", "BuildTools", "Professional", "Enterprise"):
                path = base / version / edition / "VC" / "Auxiliary" / "Build" / f"vcvars{arch}.bat"
                if path.is_file():
                    return path
    return None


def _compiler() -> tuple[str, Path | None]:
    requested = os.environ.get("CXX")
    if requested:
        compiler = shutil.which(requested)
        if not compiler:
            raise FileNotFoundError(f"CXX does not name an executable: {requested}")
        vc = None
        if os.name == "nt" and Path(compiler).stem.lower() in ("clang-cl", "cl") and not os.getenv("INCLUDE"):
            vc = _vcvars()
        return compiler, vc
    if os.name == "nt":
        if compiler := shutil.which("cl"):
            return compiler, None
        if vc := _vcvars():
            return "cl", vc
        if compiler := shutil.which("clang-cl"):
            return compiler, None
    for name in ("clang++", "g++", "c++"):
        if compiler := shutil.which(name):
            return compiler, None
    raise FileNotFoundError("Install MSVC, Clang or GCC, or set CXX to a C++17 compiler path")


def _command(compiler: str, source: Path, output: Path, shared: bool) -> list[str]:
    name = Path(compiler).stem.lower()
    if name in ("cl", "clang-cl"):
        flags = ["/nologo", "/std:c++17", "/EHsc", "/O2", "/Oi", "/Ot", "/W3", "/utf-8"]
        if name == "cl":
            flags += ["/Ob3", "/fp:fast", "/GL"]
        if shared:
            flags += ["/LD"]
        cmd = [compiler, *flags, str(source), f"/Fe{output}"]
        return cmd + (["/link", "/LTCG"] if name == "cl" else [])
    flags = ["-O3", "-std=c++17", "-pthread"]
    if shared:
        flags += ["-dynamiclib" if sys.platform == "darwin" else "-shared", "-fPIC"]
    return [compiler, *flags, str(source), "-o", str(output)]


def build_native(
    source: Path,
    *,
    shared: bool = False,
    force_rebuild: bool = False,
    build_dir: Path | None = None,
) -> Path:
    source = source.resolve(strict=True)
    compiler, vc = _compiler()
    if shared:
        suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    else:
        suffix = ".exe" if os.name == "nt" else ""
    args = _command(compiler, source, Path("build" + suffix), shared)
    key = hashlib.sha256(repr((sys.platform, platform.machine(), args, vc)).encode())
    for path in (source, *sorted(source.parent.glob("*.hpp"))):
        key.update(path.read_bytes())
    if build_dir is None:
        # Keep binaries private even on machines with a shared /tmp.
        user = f"_{os.getuid()}" if hasattr(os, "getuid") else ""
        build_dir = Path(tempfile.gettempdir()) / f"ddr_router_native{user}"
    build_dir = Path(build_dir).resolve()
    build_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "getuid") and (build_dir.stat().st_uid != os.getuid() or build_dir.stat().st_mode & 0o022):
        raise PermissionError(f"Native build directory must be private to this user: {build_dir}")
    result = build_dir / f"{source.stem}_{key.hexdigest()[:16]}{suffix}"
    if result.is_file() and not force_rebuild:
        return result

    # Each first-time builder (including threads in the same process) gets
    # private object files. Only a complete, linked binary enters the cache.
    with tempfile.TemporaryDirectory(dir=build_dir) as work:
        tmp = Path(work) / ("build" + suffix)
        if vc:
            script = Path(work) / "compile.cmd"
            script.write_text(
                f'@echo off\ncall "{vc}" >nul || exit /b 1\n'
                + subprocess.list2cmdline(args) + "\n", encoding="utf-8",
            )
            args = ["cmd.exe", "/d", "/c", script.name]
        proc = subprocess.run(args, cwd=work, capture_output=True, text=True, errors="replace")
        if proc.returncode or not tmp.is_file():
            raise RuntimeError(
                f"{compiler} failed to build {source.name} (rc={proc.returncode}):\n"
                f"{proc.stdout}\n{proc.stderr}"
            )
        try:
            os.replace(tmp, result)
        except PermissionError:
            # Windows may already have loaded another worker's build.
            if force_rebuild or not result.is_file():
                raise
    return result
