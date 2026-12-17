#!/usr/bin/env bash
# mksite.sh [commit]: install the plugin exactly as committed, where serve_exp.py finds it; prints the commit to pass as COMMIT
set -eu; R=$(cd "$(dirname "$0")/../.." && pwd); c=$(git -C $R rev-parse --short=10 "${1:-HEAD}^{commit}"); S=/mnt/work/dev_patel/lora_research/specdecode/probe/ld/site_git/$c
[ -d $S/livedraft ] || { B=$(mktemp -d /var/tmp/livedraft.XXXXXX); git -C $R archive $c | tar -x -C $B; uv pip install -q --offline --no-deps --no-build-isolation --python /mnt/work/dev_patel/lora_research/venv/skyrl-megatron/bin/python --target $S $B; rm -r $B; }; echo $c
