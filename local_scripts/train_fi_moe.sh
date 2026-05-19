#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1,2

GPUS_PER_NODE=3
MASTER_ADDR=127.0.0.1
MASTER_PORT=6000
NNODES=1
NODE_RANK=0

TOKENIZER_MODEL="/home/pb/final/fi-moe/tokenizer/fi_spm.model"
CHECKPOINT_PATH="/mnt/pb_data/fi-moe/checkpoints"
LOG_PATH="/home/pb/final/fi-moe/logs"

mkdir -p "${CHECKPOINT_PATH}" "${LOG_PATH}"

cd /home/pb/final/fi-moe/code/Megatron-LM

torchrun \
  --nproc_per_node ${GPUS_PER_NODE} \
  --nnodes ${NNODES} \
  --node_rank ${NODE_RANK} \
  --master_addr ${MASTER_ADDR} \
  --master_port ${MASTER_PORT} \
  pretrain_gpt.py \
  --save ${CHECKPOINT_PATH} \
  --load ${CHECKPOINT_PATH} \
  --train-data-path /mnt/pb_data/bin/fi_train_text_document \
  --valid-data-path /mnt/pb_data/bin/fi_val/fi_val_text_document \
  --tokenizer-type SentencePieceTokenizer \
  --tokenizer-model /home/pb/final/fi-moe/tokenizer/fi_spm.model \
  --seq-length 1024 \
  --max-position-embeddings 1024 \
  --micro-batch-size 2 \
  --global-batch-size 12 \
  --train-iters 2000 \
  --lr 3e-4 \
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
  --log-interval 10 \
  --eval-interval 200 \
  --eval-iters 20 \
  --save-interval 500 \
  --tensorboard-dir ${LOG_PATH}
  