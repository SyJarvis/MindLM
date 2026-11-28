"""Check the image's Python dependencies and loaded NCCL without initializing CUDA."""

import ctypes
from importlib.metadata import version
import json
import os
from pathlib import Path

if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError("Run this CPU check with CUDA_VISIBLE_DEVICES=''")

import torch
from flash_attn.cute import flash_attn_func
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

assert not torch.cuda.is_initialized()
expected = {
    "torch": "2.13.0+cu130",
    "transformers": "5.12.1",
    "tokenizers": "0.22.2",
    "flash-attn-4": "4.0.0b19",
    "flash-linear-attention": "0.5.2",
    "nvidia-nccl-cu13": "2.29.7",
}
versions = {name: version(name) for name in expected}
assert versions == expected, versions
assert callable(flash_attn_func) and callable(chunk_gated_delta_rule)

# torch.cuda.nccl.version() reports its compile-time version. Check the library
# actually mapped into this process as well, without creating a communicator.
paths = sorted({
    line.split()[-1]
    for line in Path("/proc/self/maps").read_text().splitlines()
    if "/libnccl.so" in line
})
assert len(paths) == 1, paths
assert "/site-packages/nvidia/nccl/lib/" in paths[0], paths
library = ctypes.CDLL(paths[0])
library.ncclGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
library.ncclGetVersion.restype = ctypes.c_int
runtime_version = ctypes.c_int()
assert library.ncclGetVersion(ctypes.byref(runtime_version)) == 0
assert runtime_version.value == 22907, runtime_version.value
assert not torch.cuda.is_initialized()

print(json.dumps({
    "versions": versions,
    "torch_cuda_build": torch.version.cuda,
    "nccl_compile_version": torch.cuda.nccl.version(),
    "nccl_runtime_version": runtime_version.value,
    "nccl_library": paths[0],
    "cuda_initialized": False,
    "gpu_execution": "not tested",
}, indent=2))
