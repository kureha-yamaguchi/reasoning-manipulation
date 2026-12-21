# Sourced by the Slurm job scripts. Builds a node-local Python environment.
# Reason: on 2026-12-20 small-file operations on /mnt/nw from l40-worker took seconds each
# (import torch took 14 minutes), and the worker /ephemeral was 100% full.
export PATH="$HOME/.local/bin:$PATH"
export LOCAL=/dev/shm/$USER-nocot-$SLURM_JOB_ID
mkdir -p "$LOCAL/tmp"
cleanup() { pkill -u "$USER" -f "vllm.entrypoints.openai.api_server.*--port ${VLLM_PORT:-none}" 2>/dev/null || true; rm -rf "$LOCAL"; }
trap cleanup EXIT
trap 'exit 143' TERM INT
export TMPDIR=$LOCAL/tmp
export UV_CACHE_DIR=$LOCAL/uv-cache
export UV_PYTHON_INSTALL_DIR=$LOCAL/uv-python
export UV_PROJECT_ENVIRONMENT=$LOCAL/venv
export UV_LINK_MODE=hardlink
export HF_HOME=/mnt/nw/home/$USER/.cache/huggingface      # large files only; worker /ephemeral is full
export HF_DATASETS_CACHE=$LOCAL/hf-datasets
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_PORT=$((20000 + SLURM_JOB_ID % 10000))
export VLLM_CACHE_ROOT=$LOCAL/vllm-cache   # the torch compile cache has many small files
mkdir -p "$HF_HOME"
echo "[env] start $(date)"
uv sync --frozen --compile-bytecode 2>&1 | tail -3
export UV_NO_SYNC=1
echo "[env] venv ready $(date): $(du -sh $LOCAL | cut -f1)"
[ -n "${NO_GPU_CHECK:-}" ] || uv run python -c "import torch; assert torch.cuda.device_count() == 1, torch.cuda.device_count(); print('GPU ok')"
