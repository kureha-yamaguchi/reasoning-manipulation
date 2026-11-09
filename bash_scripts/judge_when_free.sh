#!/usr/bin/env bash
# Detached: once the Qwen3.5 TA generator on this node's GPU $1 has exited, serve an extra shared judge there
# (port $2, memory share $3), registered in the shared URL list so scoring passes use it.
# Usage: bash bash_scripts/judge_when_free.sh <pci-order gpu> <port> [mem]
G=$1; P=$2; MEM=${3:-0.9}
log() { echo "[$(date '+%F %T')] $(hostname) GPU $G: $*"; }
while pgrep -f "[q]wen35_ta_helper.sh .*_gpu${G}_" > /dev/null; do sleep 60; done
log "generator gone; starting judge on port $P (mem $MEM)"
cd /data/math-lasr/shil6499/reasoning-manipulation-actual
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G PORT=$P JUDGE_MEM=$MEM bash bash_scripts/shared_judge.sh
