#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[build.sh] Compiling 3 sm_90a Inkling-2-Mini + DSpark CUDA extensions in parallel..."
python3 - <<'PY'
import concurrent.futures
import os
import subprocess
import sysconfig
from torch.utils.cpp_extension import include_paths, library_paths

ws = os.environ["WS_DIR"]
py_inc = sysconfig.get_path("include")
torch_incs = include_paths()
torch_libs = library_paths()
nvcc = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")

def compile_ext(rel_src: str, ext_name: str) -> None:
    src = os.path.join(ws, rel_src)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Missing CUDA source: {src}")
    out = os.path.join(ws, f"{ext_name}.so")
    cmd = [
        nvcc,
        "-O3",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "-diag-suppress", "3189,20013,20015",
        "-arch=sm_90a",
        "--shared",
        "-Xcompiler", "-fPIC,-O3",
        f"-DTORCH_EXTENSION_NAME={ext_name}",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        f"-I{py_inc}",
    ]
    for inc in torch_incs:
        cmd.append(f"-I{inc}")
    cmd.append(src)
    for lib in torch_libs:
        cmd.append(f"-L{lib}")
        cmd.append("-Xlinker")
        cmd.append(f"-rpath,{lib}")
    cmd += [
        "-ltorch", "-ltorch_python", "-ltorch_cuda", "-lc10", "-lc10_cuda",
        "-o", out,
    ]
    print(f"[build.sh] Building {ext_name} from {rel_src}...", flush=True)
    subprocess.check_call(cmd)
    print(f"[build.sh] Built {out}", flush=True)

targets = [
    ("kernels/dspark_fp8_kernels.cu", "_dspark_fp8_ext"),
    ("kernels/moe_humming_kernels.cu", "_moe_humming_ext"),
    ("kernels/sm90_dense_gemm_kernels.cu", "_sm90_dense_gemm_ext"),
]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    futs = [pool.submit(compile_ext, s, e) for s, e in targets]
    for fut in futs:
        fut.result()
PY
