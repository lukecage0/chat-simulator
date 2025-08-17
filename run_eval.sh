#!/bin/bash

# Check for required arguments
if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <model_path> <tokenizer_path> <validation_data> [max_new_tokens] [temperature] [top_p]"
  echo ""
  echo "Arguments:"
  echo "  model_path       - Path to the fine-tuned model directory"
  echo "  tokenizer_path   - Path to the tokenizer directory"
  echo "  validation_data  - Path to validation data JSON file"
  echo "  max_new_tokens   - Maximum new tokens to generate (default: 100)"
  echo "  temperature      - Sampling temperature (default: 0.7)"
  echo "  top_p           - Nucleus sampling probability (default: 0.9)"
  echo ""
  echo "Example:"
  echo "  $0 ./model ./tokenizer ./data/val.json 150 0.8 0.95"
  exit 1
fi

# Assign command-line arguments to variables
MODEL_PATH=$1
TOKENIZER_PATH=$2
VALIDATION_DATA=$3
MAX_NEW_TOKENS=${4:-100}  # Default value: 100
TEMPERATURE=${5:-0.7}     # Default value: 0.7
TOP_P=${6:-0.9}           # Default value: 0.9

# Execute the Python script
python3 evaluation_script/eval.py \
  --model_path "$MODEL_PATH" \
  --tokenizer_path "$TOKENIZER_PATH" \
  --validation_data "$VALIDATION_DATA" \
  --max_new_tokens "$MAX_NEW_TOKENS" \
  --temperature "$TEMPERATURE" \
  --top_p "$TOP_P"