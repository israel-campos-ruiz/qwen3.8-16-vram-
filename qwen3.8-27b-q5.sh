#!/bin/bash
 MODEL="Qwen3.8-27B-AD-Q5_K-Q4_K.gguf"

COMMON_ARGS=(
  -m "$MODEL"
  # Load logical layers on GPU, then selectively move FFNs
  --n-gpu-layers 999
  --fit off

  # STARTING POINT: FFN 0-38 on CPU
  --override-tensor 'blk\.([0-9]|[1-2][0-9]|3[0-8])\.ffn_.*=CPU'
  --cache-type-k q4_0
  --cache-type-v q4_0
  --ctx-size 131072
  --load-mode none
  --flash-attn on
  --batch-size 512
  --ubatch-size 512
  --threads 14
  # Qwen3.8 official Thinking Mode sampling
  --temp 1.0
  --top-p 0.95
  --top-k 20
  --min-p 0.0
  --presence-penalty 0.0
  --repeat-penalty 1.0

  # MTP
  --spec-type draft-mtp
  --spec-draft-n-max 4
  --spec-draft-type-k q4_0
  --spec-draft-type-v q4_0
  --spec-draft-p-min 0.75
  --parallel 1
  --jinja
)

run_cli() {
  llama-cli "${COMMON_ARGS[@]}"
}

run_server() {
  llama-server "${COMMON_ARGS[@]}" --host 0.0.0.0 --port 8080
}

case "$1" in
  cli)
    run_cli
    ;;
  server)
    run_server
    ;;
  *)
    echo "Usage: bash qwen.sh cli"
    echo "Usage: bash qwen.sh server"
    ;;
esac

