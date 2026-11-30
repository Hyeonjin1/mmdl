#!/usr/bin/env bash
set -euo pipefail
D=/home/gpu/projects/mmdl-bestmodel-verify
cd "$D/team"
runtime=/home/gpu/projects/mmdl-b0.UjOD9U
export PATH="$runtime/.venv/bin:$PATH"
export MMDL_INPUT="$D/input" HF_HUB_CACHE="$runtime/hf/hub" MMDL_RUN="$D/output/deployed"
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export CC="$runtime/.toolchain/env/bin/x86_64-conda-linux-gnu-gcc"
export CPATH="$runtime/.toolchain/env/include/python3.12"
printf 'commit=%s\nMMDL_INPUT=%s\nHF_HUB_CACHE=%s\nMMDL_RUN=%s\n' "$(git rev-parse HEAD)" "$MMDL_INPUT" "$HF_HUB_CACHE" "$MMDL_RUN"
nvidia-smi
python --version
python -c 'import torch, importlib.metadata as m; print({k:m.version(k) for k in ("torch","vllm","transformers","qwen-vl-utils","Pillow")},torch.version.cuda,torch.cuda.is_available())'
gcc -dumpfullversion
nvcc --version
python -m pip check
trap 'rc=$?; printf "%s %s\n" "$rc" "$(date -Is)" > "$D/output/deployed.exit"; exit "$rc"' EXIT
bash experiments/nowait/run_gpu.sh reference
