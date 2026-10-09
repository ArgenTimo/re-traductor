#!/usr/bin/env bash
# Switch speech recognition to an NVIDIA GPU (DL-26):
#   - replaces the CPU sherpa-onnx wheel in the project venv by the CUDA 12 / cuDNN 9 build
#     (k2-fsa, not on PyPI) and installs the CUDA runtime from the nvidia-*-cu12 wheels (~3 GB);
#   - downloads the fp32 Nemotron model (int8 ops are not supported by the CUDA provider).
# Needs an NVIDIA driver supporting CUDA 12. `uv sync` reinstalls the CPU wheel: run this again
# afterwards. Undo: uv sync --reinstall-package sherpa-onnx
set -euo pipefail
cd "$(dirname "$0")/.."
. scripts/_cuda_wheel.sh
nvidia-smi -L >/dev/null || { echo "nvidia-smi failed: no working NVIDIA driver" >&2; exit 1; }
install_sherpa_cuda .venv/bin/python
uv run --no-sync callsubs models download nemotron-3.5-320ms-fp32
echo "done: 'callsubs doctor' should now report ASR on NVIDIA GPU (CUDA); use 'uv run --no-sync callsubs ...'"
