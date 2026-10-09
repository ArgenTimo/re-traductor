# Sourced by enable-cuda-asr.sh and install-desktop.sh.
# The CUDA build of sherpa-onnx is not on PyPI: fetch it from a PINNED Hugging Face revision and
# verify its sha256 before installing (never install remote code from a moving branch).
SHERPA_CUDA_REV=b4ac0b6df2fc7ecac4ce47606110625e289b1e0e
SHERPA_CUDA_FILE="sherpa_onnx-1.13.8+cuda12.cudnn9.onnxruntime1.28.2-cp312-cp312-linux_x86_64.whl"
SHERPA_CUDA_SHA256=5dc95055b512babadd9798a5efcdd0a29e3d17d6a41e668198c02667a541779c
CUDA_RUNTIME_PKGS=(nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10" nvidia-cufft-cu12 nvidia-curand-cu12)

# install_sherpa_cuda <python> : replaces sherpa-onnx in that environment by the verified CUDA wheel
install_sherpa_cuda() {
  local py="$1" dir
  dir="$(mktemp -d)"
  trap 'rm -rf "$dir"' RETURN
  curl -fsSL --retry 3 -o "$dir/$SHERPA_CUDA_FILE" \
    "https://huggingface.co/csukuangfj2/sherpa-onnx-wheels/resolve/${SHERPA_CUDA_REV}/cuda/1.13.8/${SHERPA_CUDA_FILE}"
  echo "${SHERPA_CUDA_SHA256}  $dir/$SHERPA_CUDA_FILE" | sha256sum -c --quiet - \
    || { echo "sha256 mismatch for $SHERPA_CUDA_FILE — refusing to install" >&2; return 1; }
  uv pip uninstall --python "$py" sherpa-onnx sherpa-onnx-core >/dev/null 2>&1 || true
  uv pip install --python "$py" "$dir/$SHERPA_CUDA_FILE" "${CUDA_RUNTIME_PKGS[@]}"
}
