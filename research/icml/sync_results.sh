#!/bin/bash
# copy the small result files (json, md, txt, logs up to 2 MB) of the ICML follow-ups into the repo; skips checkpoints, traces and profiles
S=/mnt/work/dev_patel/lora_research/specdecode/probe/icml; T=$(cd "$(dirname "$0")" && pwd)/results
cd $S && find . \( -path ./live -o -path ./streamrec -o -path '*/prof' -o -path ./site_git -o -path ./tmp -o -path ./research -o -name cache \) -prune -o -type f \( -name '*.json' -o -name '*.md' -o -name '*.txt' -o -name '*.log' -o -name '*.jsonl' \) -size -2M -print |
  while read f; do mkdir -p "$T/$(dirname "$f")"; cp -p "$f" "$T/$f"; done
