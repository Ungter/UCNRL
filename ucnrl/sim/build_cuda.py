"""Build helper: ucnrl/sim/cuda_sim.cu -> .cache/native/ucn_cuda_<arch>_<source hash>.dll (Windows) / .so (Linux)."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]
CU_SRC = Path(__file__).resolve().parent / "cuda_sim.cu"
OUT_DIR = ROOT / ".cache" / "native"
DLL_PATH = OUT_DIR / ("ucn_cuda.dll" if os.name == "nt" else "ucn_cuda.so")


def _vcvars() -> Optional[Path]:
    """Visual Studio's vcvars64.bat, wherever it is installed: 2019 or 2022 if there is one, because nvcc can refuse a newer compiler."""
    where = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    for which in (["-version", "[16.0,18.0)"], []) if where.exists() else ():
        found = subprocess.run([str(where), "-latest", "-products", "*", *which, "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                               capture_output=True, text=True).stdout.split("\n")[0].strip()
        bat = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
        if found and bat.exists():
            return bat
    return None


def _nvcc() -> Optional[str]:
    """The CUDA toolkit's compiler: of the toolkit that CUDA_PATH names, or the one on the PATH."""
    named = Path(os.environ.get("CUDA_PATH", "")) / "bin" / "nvcc.exe"
    return str(named) if "CUDA_PATH" in os.environ and named.exists() else shutil.which("nvcc")


def _default_arch() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_86"


def ensure_built(force: bool = False, arch: Optional[str] = None) -> Path:
    """Compile once per source revision and GPU arch (sm_86 on the 3080 Ti, sm_120 on a 5090). Windows + Linux.

    Each (source hash, arch) gets its own file, built under a temporary name and renamed into place, so a rebuild never
    overwrites a library another process (a running trainer, another tab's probe) still has loaded."""
    arch = arch or _default_arch()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = ROOT / ".cache" / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha1(CU_SRC.read_bytes()).hexdigest()[:10]
    out = OUT_DIR / f"ucn_cuda_{arch}_{digest}{DLL_PATH.suffix}"
    if out.exists() and not force:
        return out
    part = out.with_name(f"{out.stem}.{os.getpid()}.part{out.suffix}")

    if os.name != "nt":
        nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
        cmd = [nvcc, "-O3", f"-arch={arch}", "--use_fast_math", "-shared", "-Xcompiler", "-fPIC", "-o", str(part), str(CU_SRC)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    else:
        vcvars, nvcc = _vcvars(), _nvcc()
        if vcvars is None:
            raise RuntimeError("Visual Studio's C++ tools were not found (install the workload \"Desktop development with C++\")")
        if nvcc is None:
            raise RuntimeError("nvcc was not found: install the CUDA toolkit")
        bat = tmp_dir / f"build_ucn_cuda_{os.getpid()}.bat"
        # Run in the project folder and with paths from there: nvcc fails when the one of its temporary files has a space in it
        here = lambda p: p.relative_to(ROOT)  # noqa: E731
        bat.write_text(
            "@echo off\r\n"
            f'call "{vcvars}"\r\n'
            f"set TEMP={here(tmp_dir)}\r\n"
            f"set TMP={here(tmp_dir)}\r\n"
            f'"{nvcc}" -O3 -arch={arch} --use_fast_math -shared -o "{here(part)}" "{here(CU_SRC)}"\r\n',
            encoding="utf-8",
        )
        res = subprocess.run(["cmd", "/c", str(here(bat))], capture_output=True, text=True, cwd=ROOT)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        for side in (".lib", ".exp"):  # MSVC import-library leftovers
            part.with_suffix(side).unlink(missing_ok=True)
    try:
        os.replace(part, out)
    except OSError:  # another process finished the same build first and has it loaded
        part.unlink(missing_ok=True)
    return out


if __name__ == "__main__":
    p = ensure_built(force=True)
    print(f"Built CUDA UCN simulator: {p}")
