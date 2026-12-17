#!/usr/bin/env bash
# py.sh <gpu> <log name> <script> args...   (inside the skyrl-lora container; extra settings via the environment)
source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$1 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} PYTHONPATH=/mnt/work/dev_patel/lora_research/specdecode/probe/pypath PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8; L=$2; shift 2
cd "$(dirname "$0")"; LD=/mnt/work/dev_patel/lora_research/specdecode/probe/icml/logs; mkdir -p $LD
exec "$LORA_ROOT/venv/skyrl-megatron/bin/python" -u "$@" > $LD/$L.log 2>&1
