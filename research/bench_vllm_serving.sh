#!/usr/bin/env bash
# End-to-end single-GPU co-located vLLM serving benchmark on dedicated idle GPU 0:
#   Arm 1: static_u80     (unmodified vLLM DFlash k=5, gpu_memory_utilization=0.80, no trainer)
#   Arm 2: fleetspec_u55  (vanilla dense 1.05B livedraft co-located on GPU 0, forced u=0.55)
#   Arm 3: protospec_u78  (ProtoSpec 63M frozen-trunk livedraft co-located on GPU 0, u=0.78!)
#   Check: fleetspec_u78  (verifies dense FleetSpec OOMs co-located at u=0.78!)
#
# Uses ONLY GPU 0 inside skyrl-lora; NEVER touches GPUs 1..6.
set -euo pipefail

GPU=0
PORT=28910
TRACE=/mnt/work/dev_patel/lora_research/data/wildchat/trace/C
DRAFTER=/mnt/work/dev_patel/lora_research/specdecode/probe/ld/once_dflash_k7
SITE_FIX=/mnt/work/dev_patel/lora_research/specdecode/probe/ld/site_fix
PS_SRC=/home/dev_patel/lora_research/livedraft/src
OUT=/mnt/work/dev_patel/lora_research/specdecode/probe/novel/serving
mkdir -p "$OUT"

LIMIT_S=${LIMIT_S:-420}
SPEED=${SPEED:-1.8}

cleanup_tag() {
  local tag=$1
  for f in sv.pid tr.pid mon.pid; do
    if [ -f "$OUT/${tag}.${f}" ]; then
      pid=$(cat "$OUT/${tag}.${f}" 2>/dev/null || true)
      if [ -n "$pid" ]; then
        if [ "$f" = "mon.pid" ]; then
          kill "$pid" 2>/dev/null || true
        else
          docker exec skyrl-lora kill -TERM "$pid" 2>/dev/null || true
        fi
      fi
      rm -f "$OUT/${tag}.${f}"
    fi
  done
  # Ensure no leftover processes on our dedicated GPU 0 / port
  docker exec skyrl-lora pkill -f "port $PORT" 2>/dev/null || true
  docker exec skyrl-lora pkill -f "dev_patel_ps_${tag}" 2>/dev/null || true
  sleep 6
  rm -rf "/dev/shm/dev_patel_ps_${tag}"
}

start_vram_monitor() {
  local tag=$1
  (
    echo "t,mem_used_mib,gpu_util" > "$OUT/vram_${tag}.csv"
    t0=$(date +%s)
    while true; do
      now=$(date +%s)
      line=$(nvidia-smi -i "$GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
      echo "$((now - t0)),${line}" >> "$OUT/vram_${tag}.csv"
      sleep 2
    done
  ) &
  echo $! > "$OUT/${tag}.mon.pid"
}

run_arm() {
  local tag=$1 mode=$2 u=$3
  echo "================================================================="
  echo "[$(date +%H:%M:%S)] Starting arm: $tag (mode=$mode, gpu_util=$u, limit=${LIMIT_S}s, speed=${SPEED}x)"
  echo "================================================================="
  cleanup_tag "$tag"
  local L="/dev/shm/dev_patel_ps_${tag}"
  local SV_ENV=()
  if [ "$mode" != "static" ]; then
    SV_ENV=(-e "LIVEDRAFT_DIR=$L" -e "LIVEDRAFT_SAMPLE=1")
  fi

  # Launch vLLM server on GPU 0 using site_fix (chunked 64MB weight install, identical across all arms)
  docker exec -d "${SV_ENV[@]}" skyrl-lora bash -c "
    echo \$\$ > $OUT/${tag}.sv.pid
    source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1
    export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
    export PATH=\$LORA_ROOT/venv/skyrl-megatron/bin:\$PATH
    export PYTHONPATH=$SITE_FIX
    export VLLM_TUNED_CONFIG_FOLDER=/mnt/work/dev_patel/lora_research/specdecode/probe/cfg/c7
    exec bash /home/dev_patel/lora_research/specdecode/trace/serve.sh $PORT $TRACE $DRAFTER dflash 5 $u > $OUT/sv_${tag}.log 2>&1
  "

  # Wait for server health
  for i in $(seq 300); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo "[$(date +%H:%M:%S)] $tag: vLLM server healthy after ${i}s"
      break
    fi
    if [ "$i" -gt 20 ] && ! docker exec skyrl-lora kill -0 "$(cat "$OUT/${tag}.sv.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
      echo "[$(date +%H:%M:%S)] $tag: vLLM server died!"
      tail -n 20 "$OUT/sv_${tag}.log"
      return 1
    fi
    sleep 1
  done

  # Launch co-located trainer on the SAME GPU 0 if not static
  if [ "$mode" = "fleetspec" ]; then
    docker exec -d \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e LIVEDRAFT_ADAM_BF16=1 \
      -e "LIVEDRAFT_YIELD_URL=http://127.0.0.1:$PORT" \
      -e LIVEDRAFT_YIELD_FINE=1 \
      -e LIVEDRAFT_YIELD_RUNNING=32 \
      skyrl-lora bash -c "
        echo \$\$ > $OUT/${tag}.tr.pid
        source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1
        export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
        export PATH=\$LORA_ROOT/venv/skyrl-megatron/bin:\$PATH
        export PYTHONPATH=$SITE_FIX
        exec python -m livedraft train --dir $L --memory-gb 24 --every 24 --publish 4 --max-rows 10000 > $OUT/tr_${tag}.log 2>&1
      "
  elif [ "$mode" = "protospec" ]; then
    docker exec -d \
      -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -e "LIVEDRAFT_YIELD_URL=http://127.0.0.1:$PORT" \
      -e LIVEDRAFT_YIELD_FINE=1 \
      -e LIVEDRAFT_YIELD_RUNNING=32 \
      skyrl-lora bash -c "
        echo \$\$ > $OUT/${tag}.tr.pid
        source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1
        export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
        export PATH=\$LORA_ROOT/venv/skyrl-megatron/bin:\$PATH
        export PYTHONPATH=$PS_SRC
        exec python -m livedraft train --dir $L --protospec --lr 6e-4 --memory-gb 24 --every 24 --publish 4 --max-rows 10000 > $OUT/tr_${tag}.log 2>&1
      "
  fi

  if [ "$mode" != "static" ]; then
    for i in $(seq 120); do
      if grep -q "reading from" "$OUT/tr_${tag}.log" 2>/dev/null; then
        echo "[$(date +%H:%M:%S)] $tag: trainer attached after ${i}s"
        break
      fi
      if [ "$i" -gt 10 ] && ! docker exec skyrl-lora kill -0 "$(cat "$OUT/${tag}.tr.pid" 2>/dev/null || echo 0)" 2>/dev/null; then
        echo "[$(date +%H:%M:%S)] $tag: trainer exited early (possible OOM)!"
        tail -n 20 "$OUT/tr_${tag}.log"
        break
      fi
      sleep 1
    done
  fi

  start_vram_monitor "$tag"

  # Replay Trace C open-loop
  docker exec skyrl-lora bash -c "
    source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1
    cd /home/dev_patel/lora_research
    exec \$LORA_ROOT/venv/skyrl-megatron/bin/python -m specdecode.trace.replay \
      --trace $TRACE/trace.jsonl --url http://127.0.0.1:$PORT \
      --out $OUT/rp_${tag}.json --limit-s $LIMIT_S --speed $SPEED
  " > "$OUT/rp_${tag}.log" 2>&1 || true

  cat "$OUT/rp_${tag}.log"
  if [ "$mode" != "static" ]; then
    echo "--- trainer tail ($tag) ---"
    tail -n 5 "$OUT/tr_${tag}.log" || true
    echo "weight swaps: $(grep -c 'drafter weights' "$OUT/sv_${tag}.log" || true)"
  fi
  cleanup_tag "$tag"
}

# Run the 3 primary single-GPU co-located arms on GPU 0
run_arm protospec_u78 protospec 0.78
run_arm fleetspec_u55 fleetspec 0.55
run_arm static_u80    static    0.80

# Quick 90s OOM verification: vanilla FleetSpec co-located at u=0.78
LIMIT_S=90 run_arm fleetspec_u78_oom fleetspec 0.78 || true

echo "ALL SERVING BENCHMARK ARMS FINISHED!"
