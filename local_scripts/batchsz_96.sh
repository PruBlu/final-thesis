#!/usr/bin/env bash
set -euo pipefail

MEGATRON_DIR="/home/pb/final/fi-moe/code/Megatron-LM"
TRAIN_DATA_PATH="/mnt/pb_data/bin/fi_train_text_document"
VALID_DATA_PATH="/mnt/pb_data/bin/fi_val/fi_val_text_document"
TOKENIZER_MODEL="/mnt/pb_data/fi-moe/tokenizer"

BASE_OUT="/mnt/pb_data/fi-moe/exp_sweeps_bs96"
NAME="bs96_lr3e-4"

OUT_DIR="${BASE_OUT}/${NAME}"
CKPT_DIR="${OUT_DIR}/ckpt"
TB_DIR="${OUT_DIR}/tb"
LOG_FILE="${OUT_DIR}/train.log"

mkdir -p "${CKPT_DIR}" "${TB_DIR}"

LR="3e-4"
TRAIN_ITERS=10000
SEQ_LEN=1024
MASTER_PORT=6010

export CUDA_VISIBLE_DEVICES=1,2
export CUDA_DEVICE_MAX_CONNECTIONS=1

cd "${MEGATRON_DIR}"

torchrun \
    --nproc_per_node=2 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr=127.0.0.1 \
    --master_port=${MASTER_PORT} \
    pretrain_gpt.py \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 1 \
    --sequence-parallel \
    --save "${CKPT_DIR}" \
    --load "${CKPT_DIR}" \
    --train-data-path "${TRAIN_DATA_PATH}" \
    --valid-data-path "${VALID_DATA_PATH}" \
    --tokenizer-type SentencePieceTokenizer \
    --tokenizer-model "${TOKENIZER_MODEL}" \
    --seq-length ${SEQ_LEN} \
    --max-position-embeddings ${SEQ_LEN} \
    --micro-batch-size 4 \
    --global-batch-size 96 \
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