
# **Chat-Simulator: Mistral Fine-tuning Project**

This repository provides tools for fine-tuning and evaluating a Mistral language model using metrics like relevance, perplexity, and diversity. It supports fine-tuning with custom datasets and evaluating model performance.

---

## **⚠️ Security and Privacy Notice**

**IMPORTANT**: Before using this repository, please ensure:
- **No personal or sensitive data** is included in your training datasets
- **No API keys, passwords, or credentials** are hardcoded in scripts
- **No real chat conversations** containing personal information are committed to the repository
- Use the provided `.gitignore` file to prevent accidental commits of sensitive files

This repository is designed for educational and research purposes. Always review your data for privacy concerns before training models.

---

## **Features**
- Fine-tune the Mistral model with custom datasets.
- Generate responses using the fine-tuned model.
- Evaluate responses with the following metrics:
  - **Relevance**: Cosine similarity between generated responses and ground truth.
  - **Perplexity**: Measures the fluency of generated text.
  - **Diversity**: Distinct-1 and Distinct-2 metrics to evaluate lexical diversity.


---

## **Prerequisites**

### **1. Install Dependencies**
Install the required Python libraries:
```bash
pip3 -r requirements.txt 
```

### **2. Files and Directories**
Ensure the following:
- Your fine-tuned model and tokenizer are saved locally (e.g., `model/` and `tokenizer/`).
- Your validation dataset is in JSON format, structured as a list of conversations

---

## **Usage**

---

## **Fine-Tuning**

### **1. Prepare the Training Script**
A script for fine-tuning (`fine_tune_model.py`) is provided. You can run it to fine-tune the model on your dataset.

### **2. Run Fine-Tuning**
Execute the following command to fine-tune the Mistral model:
```bash
python3 fine_tune_model.py \
  --model_name_or_path <pretrained_model_path> \
  --dataset_path <training_data_path> \
  --output_dir <output_model_dir> \
  --num_train_epochs 3 \
  --per_device_train_batch_size 8 \
  --learning_rate 5e-5 \
  --save_steps 500 \
  --logging_dir <logging_dir>
```

#### Arguments:
- `model_name_or_path`: Path to the pretrained Mistral model (or Hugging Face model name).
- `dataset_path`: Path to the training dataset (JSON format).
- `output_dir`: Directory to save the fine-tuned model.
- `num_train_epochs`: Number of epochs for training.
- `per_device_train_batch_size`: Batch size for training.
- `learning_rate`: Learning rate for optimization.
- `save_steps`: Save model checkpoints after these many steps.
- `logging_dir`: Directory for logging training metrics.

### **3. Example Command**
```bash
python3 fine_tune_model.py \
  --model_name_or_path mistralai/mistral-7b-v0.1 \
  --dataset_path ./training_data.json \
  --output_dir ./fine_tuned_model \
  --num_train_epochs 3 \
  --per_device_train_batch_size 8 \
  --learning_rate 5e-5 \
  --save_steps 500 \
  --logging_dir ./logs
```

---

## Evaluation
A shell script `run_evaluation.sh` is provided for convenience. It accepts the following arguments:
- `model_path`: Path to the fine-tuned model.
- `tokenizer_path`: Path to the tokenizer.
- `validation_data`: Path to the validation data JSON file.
- `max_new_tokens` (optional): Maximum number of new tokens to generate (default: 100).
- `temperature` (optional): Sampling temperature (default: 0.7).
- `top_p` (optional): Nucleus sampling probability (default: 0.9).

#### Run the Script:
```bash
./run_evaluation.sh <model_path> <tokenizer_path> <validation_data> [max_new_tokens] [temperature] [top_p]
```

#### Example:
```bash
./run_evaluation.sh ./model ./tokenizer ./path to json 150 0.8 0.95
```

---

## **Output**
The evaluation generates:
1. **Generated Responses**: The model's responses for each conversation.
2. **Relevance Score**: A value indicating the semantic similarity between generated responses and ground truth.
3. **Perplexity**: A measure of text fluency.
4. **Diversity Metrics**: Distinct-1 and Distinct-2 scores.

Sample output:
```
Generated Responses:
....

Relevance Score: ...
Perplexity: ....
Diversity Scores: {'Distinct-1': ...., 'Distinct-2': ....}
```

---

## **Project Structure**
```
.
├── evaluation_script/evaluate_model.py     # Main Python script for evaluation.
├── run_evaluation.sh     # Shell script for running the evaluation.
├── model/                # Directory for the fine-tuned model.
├── tokenizer/            # Directory for the tokenizer.
├── finetuning_script/    # Directory for fine-tuning scripts.
├── data/                 # Directory for dataset in JSON format.
└── README.md             # This file.
```

---

## **Contributing**
Feel free to submit issues or create pull requests if you have suggestions for improvements.

