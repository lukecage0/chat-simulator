from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer, util
import torch
import json
import argparse
import os

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model performance")
    parser.add_argument("--model_path", required=True, help="Path to the fine-tuned model")
    parser.add_argument("--tokenizer_path", required=True, help="Path to the tokenizer")
    parser.add_argument("--validation_data", required=True, help="Path to validation data JSON file")
    parser.add_argument("--max_new_tokens", type=int, default=100, help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Nucleus sampling probability")
    return parser.parse_args()

# Generate responses
def generate_responses(dataset, tokenizer, model, max_new_tokens=100, temperature=0.7, top_p=0.9):
    chat_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer
    )
    responses = []
    for conversation in dataset:
        context = "\n".join(
            [f"{msg['sender']}: {msg['text']}" for msg in conversation if msg['text'] != "<EOL>"]
        ) + "\n"
        response = chat_pipeline(
            context,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
        )
        responses.append(response[0]["generated_text"].strip())
    return responses

# Calculate relevance
def calculate_relevance(generated_responses, val_data):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    similarities = []
    for i, conversation in enumerate(val_data):
        if i < len(generated_responses):
            ground_truth_message = conversation[-2]["text"]
            generated_message = generated_responses[i].split(":", 1)[-1].strip()
            embedding_1 = model.encode(generated_message, convert_to_tensor=True)
            embedding_2 = model.encode(ground_truth_message, convert_to_tensor=True)
            similarity = util.cos_sim(embedding_1, embedding_2).item()
            similarities.append(similarity)
    return sum(similarities) / len(similarities) if similarities else 0

# Calculate perplexity
def calculate_perplexity(generated_responses, tokenizer, model):
    encodings = tokenizer("\n".join(generated_responses), return_tensors="pt")
    max_length = tokenizer.model_max_length
    stride = 512
    lls = []
    for i in range(0, encodings.input_ids.size(1), stride):
        begin_loc = max(i + stride - max_length, 0)
        end_loc = i + stride
        trg_len = end_loc - i
        input_ids = encodings.input_ids[:, begin_loc:end_loc]
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100
        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            log_likelihood = outputs.loss * trg_len
        lls.append(log_likelihood)
    perplexity = torch.exp(torch.stack(lls).sum() / encodings.input_ids.size(1))
    return perplexity.item()

# Calculate diversity
def calculate_diversity(generated_responses):
    unigrams, bigrams, total_tokens = set(), set(), 0
    for text in generated_responses:
        tokens = text.split()
        total_tokens += len(tokens)
        unigrams.update(tokens)
        bigrams.update(zip(tokens[:-1], tokens[1:]))
    distinct_1 = len(unigrams) / total_tokens if total_tokens > 0 else 0
    distinct_2 = len(bigrams) / total_tokens if total_tokens > 0 else 0
    return {"Distinct-1": distinct_1, "Distinct-2": distinct_2}

def main():
    args = parse_args()
    
    # Validate file paths exist
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model path not found: {args.model_path}")
    if not os.path.exists(args.tokenizer_path):
        raise FileNotFoundError(f"Tokenizer path not found: {args.tokenizer_path}")
    if not os.path.exists(args.validation_data):
        raise FileNotFoundError(f"Validation data not found: {args.validation_data}")

    # Load model and tokenizer
    finetuned_model = AutoModelForCausalLM.from_pretrained(args.model_path)
    finetuned_tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    finetuned_model.resize_token_embeddings(len(finetuned_tokenizer))

    # Load validation data
    with open(args.validation_data, "r") as f:
        val_data = json.load(f)

    # Generate responses and evaluate
    generated_responses = generate_responses(val_data, finetuned_tokenizer, finetuned_model, 
                                          args.max_new_tokens, args.temperature, args.top_p)
    print("Generated Responses:", generated_responses)

    relevance = calculate_relevance(generated_responses, val_data)
    print(f"Relevance Score: {relevance:.4f}")

    perplexity = calculate_perplexity(generated_responses, finetuned_tokenizer, finetuned_model)
    print(f"Perplexity: {perplexity:.2f}")

    diversity = calculate_diversity(generated_responses)
    print(f"Diversity Scores: {diversity}")

if __name__ == "__main__":
    main()