#!/usr/bin/env bash
# Detached on htc-g054 (job 9309757): once all 30 Qwen3.5 TA CoTs are scored (qwen35_score_loop.sh), run the TA
# labelling/analyses, then Sec 5 stage 2 (refusal directions, ortho models, layer selection, final generation, scores)
# on GPU 1 with the shared judge on GPU 0. Prefill (stage 5) and capability evals (stage 3) are launched separately.
set -uo pipefail
cd /data/math-lasr/shil6499/rm-qwen35
RUN=results/thought_anchors/Qwen/Qwen3.5-9B/20261106-193653-952c094
M=Qwen/Qwen3.5-9B
LOG=logs/full_stack/Qwen3.5-9B_stage2; mkdir -p "$LOG" logs/thought_anchors
# compile caches off /home (20 GB quota; vLLM's torch.compile cache filled it on 2026-11-10)
export VLLM_CACHE_ROOT=/mnt/weka/scratch/$USER/cache/vllm TRITON_CACHE_DIR=/mnt/weka/scratch/$USER/cache/triton \
    TORCHINDUCTOR_CACHE_DIR=/mnt/weka/scratch/$USER/cache/inductor
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_FLASHINFER_SAMPLER=0 HF_HUB_CACHE=/mnt/weka/scratch/$USER/hf/hub HF_HUB_OFFLINE=1
GPU=${GPU:-GPU-b5dd5cf5-61e0-f158-012b-49653dd250e8}  # htc-g054 bus 65 (Slurm GPU 1); UUID, since vLLM misread numeric ids
log() { echo "[$(date '+%F %T')] $*"; }
URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
J54=$(grep -m1 htc-g054 /data/math-lasr/shil6499/judge/urls)  # stage 2 outlives htc-g053
( log "Stage 2 from phase ${STAGE2_START:-2}: refusal directions (Sec 5), layers ${LAYERS:=13,15,17,19,21,23,25}, GPU $GPU, judge ${J54:-${URLS%%,*}}"
  CUDA_VISIBLE_DEVICES=$GPU JUDGE_URL=${J54:-${URLS%%,*}} VLLM_TP_SIZE=1 bash bash_scripts/run_pipeline.sh --model_name "$M" \
      --layers "$LAYERS" --start_phase "${STAGE2_START:-2}" > "$LOG/2_directions.log" 2>&1 && log "Stage 2 done" || log "Stage 2 FAILED (see $LOG/2_directions.log)" ) &
STAGE2=$!
until grep -q "all 30 CoTs scored" logs/qwen35/score_loop.log 2>/dev/null; do sleep 300; done
URLS=$(paste -sd, /data/math-lasr/shil6499/judge/urls)
J54=$(grep -m1 htc-g054 /data/math-lasr/shil6499/judge/urls)  # stage 2 outlives htc-g053
log "TA labelling and analyses (judges $URLS; encoder on the judge GPU, bus 17)"
B=logs/thought_anchors/$(basename "$RUN")
STANCE_JUDGE_URLS=$URLS uv run python -m utils.heuristic.ta_stance --run_dir "$RUN" --threads 512 > "${B}_stance.log" 2>&1 || log "ta_stance FAILED"
STRONGREJECT_VLLM_URL=${URLS%%,*} uv run python -m utils.heuristic.ta_taxonomy --run_dir "$RUN" > "${B}_taxonomy.log" 2>&1 || log "ta_taxonomy FAILED"
for e in cosine stance; do
    CUDA_VISIBLE_DEVICES=${ENC_GPU:-GPU-fae060a2-db96-eded-df0e-df518477ea75} uv run python -m utils.heuristic.ta_analyse --run_dir "$RUN" --equivalence $e > "${B}_analyse_$e.log" 2>&1 || log "ta_analyse $e FAILED"
    uv run python -m utils.heuristic.ta_plot --run_dir "$RUN" --equivalence $e >> "${B}_analyse_$e.log" 2>&1
done
log "TA done: $RUN/analysis"
wait $STAGE2
log "finish script done"
