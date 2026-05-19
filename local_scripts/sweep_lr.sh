#!/usr/bin/env bash
set -euo pipefail

MEGATRON_DIR="/home/pb/final/fi-moe/code/Megatron-LM"
TRAIN_DATA_PATH="/mnt/pb_data/bin/fi_train_text_document"
VALID_DATA_PATH="/mnt/pb_data/bin/fi_val/fi_val_text_document"
TOKENIZER_MODEL="/mnt/pb_data/fi-moe/tokenizer.model"
BASE_OUT="/mnt/pb_data/fi-moe/exp_sweeps_2"

mkdir -p "${BASE_OUT}"

TRAIN_ITERS=6000
SEQ_LEN=1024

run_one() {
  local GPU_ID=$1
  local MASTER_PORT=$2
  local LR=$3
  local GBS=$4
  local MBS=$5
  local NAME=$6

  local OUT_DIR="${BASE_OUT}/${NAME}"
  local CKPT_DIR="${OUT_DIR}/ckpt"
  local TB_DIR="${OUT_DIR}/tb"
  local LOG_FILE="${OUT_DIR}/train.log"

  mkdir -p "${CKPT_DIR}" "${TB_DIR}"

  CUDA_VISIBLE_DEVICES=${GPU_ID} \
  torchrun \
    --nproc_per_node=1 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=${MASTER_PORT} \
    pretrain_gpt.py \
    --save "${CKPT_DIR}" \
    --load "${CKPT_DIR}" \
    --train-data-path "${TRAIN_DATA_PATH}" \
    --valid-data-path "${VALID_DATA_PATH}" \
    --tokenizer-type SentencePieceTokenizer \
    --tokenizer-model "${TOKENIZER_MODEL}" \
    --seq-length ${SEQ_LEN} \
    --max-position-embeddings ${SEQ_LEN} \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --train-iters ${TRAIN_ITERS} \
    --lr ${LR} \
    --min-lr 1e-5 \
    --lr-decay-style cosine \
    --weight-decay 0.1 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --init-method-std 0.02 \
    --num-layers 12 \
    --hidden-size 768 \
    --num-attention-heads 12 \
    --ffn-hidden-size 3072 \
    --no-gradient-accumulation-fusion \
    --swiglu \
    --normalization RMSNorm \
    --disable-bias-linear \
    --position-embedding-type rope \
    --untie-embeddings-and-output-weights \
    --num-experts 4 \
    --expert-model-parallel-size 1 \
    --moe-router-topk 1 \
    --moe-router-pre-softmax \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff 1e-2 \
    --moe-token-dispatcher-type allgather \
    --moe-per-layer-logging \
    --bf16 \
    --log-interval 20 \
    --eval-interval 200 \
    --eval-iters 20 \
    --save-interval 1000 \
    --tensorboard-dir "${TB_DIR}" \
    > "${LOG_FILE}" 2>&1
}

cd "${MEGATRON_DIR}"

declare -A PIDS

# 先启动前三个任务
run_one 0 6000 1e-4 24 2 "lr1e-4_gbs24" &
PIDS[0]=$!

run_one 1 6001 3e-4 24 2 "lr3e-4_gbs24" &
PIDS[1]=$!

run_one 2 6002 4e-4 24 2 "lr4e-4_gbs24" &
PIDS[2]=$!

# 谁先结束，谁接 6e-4
LAUNCHED_6E4=0

while [ "${LAUNCHED_6E4}" -eq 0 ]; do
  for GPU in 0 1 2; do
    PID=${PIDS[$GPU]}

    if ! kill -0 "${PID}" 2>/dev/null; then
      wait "${PID}" || true

      echo "GPU ${GPU} is free. Launching lr6e-4_gbs24 on GPU ${GPU}"

      run_one "${GPU}" $((6100 + GPU)) 6e-4 24 2 "lr6e-4_gbs24" &
      PIDS[$GPU]=$!

      LAUNCHED_6E4=1
      break
    fi
  done

  sleep 10
done

# 等所有任务结束
for GPU in 0 1 2; do
  wait "${PIDS[$GPU]}" || true
done

echo "All 4 experiments finished."