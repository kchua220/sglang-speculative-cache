#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
case "${1:-}" in
  build)
    image="${2:?Pass a destination image tag}"
    commit="$(git rev-parse HEAD)"
    docker build --platform linux/amd64 --target framework_final \
      --build-arg BRANCH_TYPE=local --build-arg CUDA_VERSION=13.0.3 \
      --build-arg PYTHON_VERSION=3.12 --build-arg SGLANG_BUILD_COMMIT="$commit" \
      --label "org.opencontainers.image.revision=$commit" \
      -f docker/Dockerfile -t "$image" .
    ;;
  check)
    test "$(uname -s)-$(uname -m)" = Linux-x86_64
    command -v git >/dev/null
    nvcc --version
    nvidia-smi
    df -h /dev/shm "${HF_HOME:-/workspace}"
    grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
    python - <<'PY'
from importlib.metadata import version
import sys
import torch

assert sys.version_info[:2] == (3, 12), sys.version
assert torch.__version__.split("+")[0] == "2.14.1", torch.__version__
assert torch.version.cuda == "13.0", torch.version.cuda
assert version("flashinfer-python") == "0.7.1"
assert torch.cuda.device_count() == 1, torch.cuda.device_count()
assert "RTX 5090" in torch.cuda.get_device_name(0)
assert torch.cuda.get_device_capability(0) == (12, 0)
assert torch.cuda.is_bf16_supported()
print("PyTorch sees one BF16-capable RTX 5090 (SM 12.0)")
PY
    ;;
  models)
    target_revision="${2:?Pass the target SHA}"
    draft_revision="${3:?Pass the draft SHA}"
    [[ "$target_revision" =~ ^[a-f0-9]{40}$ && "$draft_revision" =~ ^[a-f0-9]{40}$ ]]
    hf download Qwen/Qwen3-8B --revision "$target_revision"
    hf download z-lab/Qwen3-8B-DFlash-b16 --revision "$draft_revision"
    ;;
  *)
    echo "Usage: $0 {build IMAGE_TAG | check | models TARGET_SHA DRAFT_SHA}" >&2
    exit 2
    ;;
esac
