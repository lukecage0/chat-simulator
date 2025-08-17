import argparse
import json
import torch
from transformers import (AutoTokenizer, AutoModelForCausalLM, Trainer, 
                          TrainingArguments, DataCollatorForLanguageModeling)
from peft import get_peft_model, LoraConfig
from transformers import BitsAndBytesConfig
from datasets import Dataset, DatasetDict

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune the Mistral model with LoRA.")
    parser.add_argument("--model_id", required=True, help="Model ID (e.g., mistralai/Mistral-7B-v0.1")
    parser.add_argument("--data_folder", required=True, help="Path to the data folder containing JSON files")
    parser.add_argument("--output_dir", required=True, help="Directory to save the fine-tuned model and tokenizer")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs (default: 25)")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size for training (default: 2)")
    parser.add_argument("--special_tokens", type=str, help="Comma-separated list of special tokens to add")
    parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank (default: 32)")
    parser.add_argument("--lora_alpha", type=int, default=16, help="LoRA alpha (default: 16)")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout rate (default: 0.1)")
    parser.add_argument("--target_modules", type=str, default="q_proj,v_proj,k_proj,o_proj", 
                        help="Comma-separated list of target modules for LoRA")
    return parser.parse_args()

def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def flatten_conversations(data):
    messages = []
    for conversation in data:
        for msg in conversation:
            if msg['text'] == '<EOL>':
                messages.append('<EOL>')
            else:
                messages.append(f"<SENDER: {msg['sender']}> {msg['text']}")
    return messages

def tokenize_function(examples, tokenizer):
    encoding = tokenizer(
        examples['text'],
        padding="max_length",
        truncation=True,
        max_length=256
    )
    encoding['labels'] = encoding['input_ids'].copy()
    return encoding

def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '<pad>'})

    if args.special_tokens:
        special_tokens = args.special_tokens.split(',')
        tokenizer.add_tokens(special_tokens)

    tokenizer.save_pretrained(f"{args.output_dir}/custom_tokenizer")

    train_data = load_data(f"{args.data_folder}/train.json")
    val_data = load_data(f"{args.data_folder}/val.json")
    test_data = load_data(f"{args.data_folder}/test.json")

    train_messages = flatten_conversations(train_data)
    val_messages = flatten_conversations(val_data)
    test_messages = flatten_conversations(test_data)

    dataset = DatasetDict({
        'train': Dataset.from_dict({'text': train_messages}),
        'validation': Dataset.from_dict({'text': val_messages}),
        'test': Dataset.from_dict({'text': test_messages})
    })

    tokenized_datasets = dataset.map(
        lambda examples: tokenize_function(examples, tokenizer),
        batched=True,
        remove_columns=["text"]
    )

    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    model.resize_token_embeddings(len(tokenizer))

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=quantization_config,
        device_map="auto"
    )

    target_modules_list = args.target_modules.split(',')

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules_list,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8
    )

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        save_steps=5000,
        save_total_limit=4,
        logging_dir=f"{args.output_dir}/logs",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=2,
        num_train_epochs=args.epochs,
        learning_rate=1e-4,
        weight_decay=0.01,
        logging_steps=100,
        save_strategy="epoch",
        fp16=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        data_collator=data_collator
    )

    model.to("cuda")
    trainer.train()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Fine-tuning complete. Model and tokenizer saved to '{args.output_dir}'")

if __name__ == "__main__":
    main()