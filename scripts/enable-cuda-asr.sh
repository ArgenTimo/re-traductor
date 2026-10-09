#!/usr/bin/env bash
# Switch speech recognition to an NVIDIA GPU (DL-26):
#   - replaces the CPU sherpa-onnx wheel in the project venv by the CUDA 12 / cuDNN 9 build
#     (k2-fsa, not on PyPI) and installs the CUDA runtime from the nvidia-*-cu12 wheels (~3 GB);
#   - downloads the fp32 Nemotron model (int8 ops are not supported by the CUDA provider).
# Needs an NVIDIA driver supporting CUDA 12. `uv sync` reinstalls the CPU wheel: run this again
# afterwards. Undo: uv sync --reinstall-package sherpa-onnx
set -euo pipefail
cd "$(dirname "$0")/.."
VER=1.13.8
WHEEL="https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/main/cuda/${VER}/sherpa_onnx-${VER}+cuda12.cudnn9.onnxruntime1.28.2-cp312-cp312-linux_x86_64.whl"
nvidia-smi -L >/dev/null || { echo "nvidia-smi failed: no working NVIDIA driver" >&2; exit 1; }
uv pip uninstall sherpa-onnx sherpa-onnx-core >/dev/null 2>&1 || true
uv pip install "$WHEEL" nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10" \
  nvidia-cufft-cu12 nvidia-curand-cu12
uv run --no-sync callsubs models download nemotron-3.5-320ms-fp32
echo "done: 'callsubs doctor' should now report ASR on NVIDIA GPU (CUDA); use 'uv run --no-sync callsubs ...'"
