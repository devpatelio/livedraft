#!/usr/bin/env bash
# mps_check.sh <gpu>: start an MPS daemon for one GPU inside skyrl-lora, run two small torch clients through it at once, stop it. Prints what worked.
g=$1; PD=/tmp/mpsx_$g; docker exec skyrl-lora bash -c "rm -rf $PD ${PD}_log; mkdir -p $PD ${PD}_log; export CUDA_VISIBLE_DEVICES=$g CUDA_MPS_PIPE_DIRECTORY=$PD CUDA_MPS_LOG_DIRECTORY=${PD}_log; nvidia-cuda-mps-control -d && echo daemon up"
C='import torch,time; x=torch.randn(8192,8192,device="cuda"); torch.cuda.synchronize(); t=time.time(); [x@x for _ in range(50)]; torch.cuda.synchronize(); print("client ok", round(time.time()-t,2), "s")'
for p in 100 30; do docker exec -e CUDA_VISIBLE_DEVICES=$g -e CUDA_MPS_PIPE_DIRECTORY=$PD -e CUDA_MPS_LOG_DIRECTORY=${PD}_log -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$p skyrl-lora bash -c "source /home/dev_patel/lora_research/env.sh >/dev/null 2>&1; \$LORA_ROOT/venv/skyrl-megatron/bin/python -c '$C'" 2>&1 | tail -2 | sed "s/^/[$p%] /" & done; wait
docker exec skyrl-lora bash -c "grep -v shutdown ${PD}_log/server.log | tail -5; echo quit | CUDA_MPS_PIPE_DIRECTORY=$PD nvidia-cuda-mps-control"
