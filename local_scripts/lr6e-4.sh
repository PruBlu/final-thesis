cd /home/pb/final/fi-moe/code/Megatron-LM


CUDA_VISIBLE_DEVICES=0 \
torchrun \
  --nproc_per_node=1 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=40173 \
  pretrain_gpt.py \
  --save /mnt/pb_data/fi-moe/exp_sweeps/lr6e-4_gbs24/ckpt \
  --load /mnt/pb_data/fi-moe/exp_sweeps/lr6e-4_gbs24/ckpt \
  --train-data-path /mnt/pb_data/bin/fi_train_text_document \
  --valid-data-path /mnt/pb_data/bin/fi_val/fi_val_text_document \
  --tokenizer-type SentencePieceTokenizer \
  --tokenizer-model /home/pb/final/fi-moe/tokenizer/fi_spm.model \
  --seq-length 1024 \
  --max-position-embeddings 1024 \
  --micro-batch-size 2 \
  --global-batch-size 24 \
  --train-iters 6000 \
  --lr 6e-4 \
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
  --tensorboard-dir /mnt/pb_data/fi-moe/exp_sweeps/lr6e-4_gbs24/tb \
  > /mnt/pb_data/fi-moe/exp_sweeps/lr6e-4_gbs24/train.log 2>&1 &