#!/bin/bash

# Shell script for fine-tuning Mistral model with LoRA parameters

# Help message
if [ "$1" == "--help" ] || [ $# -lt 8 ]; then
  echo "Usage: $0 MODEL_ID DATA_FOLDER OUTPUT_DIR EPOCHS R LORA_ALPHA LORA_DROPOUT TARGET_MODULES"
  echo "Parameters:"
  echo "  MODEL_ID       - ID of the model to fine-tune (e.g., mistralai/Mistral-7B-v0.1)"
  echo "  DATA_FOLDER    - Path to folder containing train.json, val.json, test.json"
  echo "  OUTPUT_DIR     - Directory to save fine-tuned model"
  echo "  EPOCHS         - Number of training epochs"
  echo "  R              - LoRA rank (e.g., 32)"
  echo "  LORA_ALPHA     - LoRA alpha (e.g., 16)"
  echo "  LORA_DROPOUT   - LoRA dropout (e.g., 0.1)"
  echo "  TARGET_MODULES - Comma-separated list of target modules (e.g., q_proj,v_proj)"
  exit 1
fi

# Set arguments
MODEL_ID=$1
DATA_FOLDER=$2
OUTPUT_DIR=$3
EPOCHS=$4
R=$5
LORA_ALPHA=$6
LORA_DROPOUT=$7
TARGET_MODULES=$8

# Run the Python script
python finetuning_script/finetune_model_conv_seprated.py \
  --model_id $MODEL_ID \
  --data_folder $DATA_FOLDER \
  --output_dir $OUTPUT_DIR \
  --epochs $EPOCHS \
  --r $R \
  --lora_alpha $LORA_ALPHA \
  --lora_dropout $LORA_DROPOUT \
  --target_modules $TARGET_MODULES