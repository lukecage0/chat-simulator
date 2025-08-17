#!/bin/bash

# Shell script for fine-tuning Mistral model with LoRA parameters

# Help message
if [ "$1" == "--help" ] || [ $# -lt 8 ]; then
  echo "Usage: $0 MODEL_ID DATA_FOLDER OUTPUT_DIR EPOCHS BATCH_SIZE SPECIAL_TOKENS LORA_R LORA_ALPHA LORA_DROPOUT TARGET_MODULES"
  echo
  echo "Parameters:"
  echo "  MODEL_ID        - ID of the model to fine-tune (e.g., mistralai/Mistral-7B-v0.1)"
  echo "  DATA_FOLDER     - Path to folder containing train.json, val.json, test.json"
  echo "  OUTPUT_DIR      - Directory to save fine-tuned model"
  echo "  EPOCHS          - Number of training epochs (e.g., 25)"
  echo "  BATCH_SIZE      - Batch size for training (e.g., 4)"
  echo "  SPECIAL_TOKENS  - Comma-separated list of special tokens to add (e.g., '<EOL>,<SENDER: Punkjellyfush>')"
  echo "  LORA_R          - LoRA rank (e.g., 32)"
  echo "  LORA_ALPHA      - LoRA alpha (e.g., 16)"
  echo "  LORA_DROPOUT    - LoRA dropout (e.g., 0.1)"
  echo "  TARGET_MODULES  - Comma-separated list of target modules (e.g., 'q_proj,v_proj,k_proj,o_proj')"
  echo
  echo "Example:"
  echo "  $0 unsloth/mistral-7b-bnb-4bit ./data ./mistral_finetuned 30 4 '<EOL>,<SENDER: Punkjellyfush>' 32 16 0.1 'q_proj,v_proj,k_proj,o_proj'"
  exit 1
fi

# Set arguments
MODEL_ID=$1
DATA_FOLDER=$2
OUTPUT_DIR=$3
EPOCHS=$4
BATCH_SIZE=$5
SPECIAL_TOKENS=$6
LORA_R=$7
LORA_ALPHA=$8
LORA_DROPOUT=$9
TARGET_MODULES=${10}

# Run the Python script
python finetuning_script/finetune_model_with_special_tokens.py \
  --model_id "$MODEL_ID" \
  --data_folder "$DATA_FOLDER" \
  --output_dir "$OUTPUT_DIR" \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --special_tokens "$SPECIAL_TOKENS" \
  --lora_r "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --lora_dropout "$LORA_DROPOUT" \
  --target_modules "$TARGET_MODULES"