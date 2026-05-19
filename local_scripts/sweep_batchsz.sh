#!/usr/bin/env bash
set -euo pipefail

MEGATRON_DIR="/home/pb/final/fi-moe/code/Megatron-LM"
TRAIN_DATA_PATH="/mnt/pb_data/bin/fi_train_text_document"
VALID_DATA_PATH="/mnt/pb_data/bin/fi_val/fi_val_text_document"
TOKENIZER_MODEL="/home/pb/final/fi-moe/tokenizer/fi_spm.model"
BASE_OUT="/mnt/pb_data/fi-moe/exp_sweeps_bs"

mkdir -p "${BASE_OUT}"

LR="3e-4"
TRAIN_ITERS=10000
SEQ_LEN=1024

run_one() {
  local GPU_ID=$1
  local MASTER_PORT=$2
  local GBS=$3
  local MBS=$4
  local NAME=$5

  local OUT_DIR="${BASE_OUT}/${NAME}"
  local CKPT_DIR="${OUT_DIR}/ckpt"
  local TB_DIR="${OUT_DIR}/tb"
  local LOG_FILE="${OUT_DIR}/train.log"

  mkdir -p "${CKPT_DIR}" "${TB_DIR}"

  (
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=${GPU_ID}

    cd "${MEGATRON_DIR}"

    echo "[INFO] starting ${NAME} on physical GPU ${GPU_ID}" | tee -a "${LOG_FILE}"
    echo "[INFO] master_port=${MASTER_PORT}, gbs=${GBS}, mbs=${MBS}, lr=${LR}" | tee -a "${LOG_FILE}"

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
      --min-lr 3e-5 \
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
      2>&1 | tee -a "${LOG_FILE}"
  )
}

wait_for_gpu_free() {
  local GPU_ID=$1
  while true; do
    local COUNT
    COUNT=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | wc -l)
    local GPU_PROCS
    GPU_PROCS=$(nvidia-smi -i ${GPU_ID} --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -vc '^$' || true)
    if [ "${GPU_PROCS}" -eq 0 ]; then
      echo "[INFO] GPU ${GPU_ID} is now free."
      break
    fi
    echo "[INFO] GPU ${GPU_ID} still busy, waiting 30s..."
    sleep 30
  done
}

GBS_LIST=(24 48 96)
MBS_LIST=(1 2 4)

run_one 1 6101 "${GBS_LIST[0]}" "${MBS_LIST[0]}" "lr3e-4_gbs${GBS_LIST[0]}_${MBS_LIST[0]}" &
PID1=$!

run_one 2 6102 "${GBS_LIST[1]}" "${MBS_LIST[1]}" "lr3e-4_gbs${GBS_LIST[1]}_${MBS_LIST[1]}" &
PID2=$!

run_one 0 6100 "${GBS_LIST[2]}" "${MBS_LIST[2]}" "lr3e-4_gbs${GBS_LIST[2]}_${MBS_LIST[2]}" &
PID0=$!

wait ${PID1} ${PID2} ${PID0}
echo "All batch-size sweep experiments finished."