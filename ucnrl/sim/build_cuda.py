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

VCVARS_CANDIDATES = [
    r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
]

NVCC_CANDIDATES = [
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvcc.exe",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvcc.exe",
]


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
        vcvars = next((p for p in VCVARS_CANDIDATES if os.path.exists(p)), None)
        nvcc = next((p for p in NVCC_CANDIDATES if os.path.exists(p)), "nvcc")
        if vcvars is None:
            raise RuntimeError("Could not locate Visual Studio 2022 vcvars64.bat")
        bat = tmp_dir / f"build_ucn_cuda_{os.getpid()}.bat"
        bat.write_text(
            "@echo off\r\n"
            f'call "{vcvars}"\r\n'
            f"set TEMP={tmp_dir}\r\n"
            f"set TMP={tmp_dir}\r\n"
            f'"{nvcc}" -O3 -arch={arch} --use_fast_math -shared -o "{part}" "{CU_SRC}"\r\n',
            encoding="utf-8",
        )
        res = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True)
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
