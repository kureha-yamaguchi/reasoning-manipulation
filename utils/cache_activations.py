"""
Cache residual stream activations from a number of specified layers
Depending on the argument specified in --type, the following is cached:
if 'cot': average activation is taken across all cot token activations up to and including </think>
if 'baseline': average activation is taken across 3 tokens at the end-of-prompt unless the model is Qwen/Qwen3-8B, in which case the last 5 tokens at the end-of-prompt tokens are taken
if 'prompt': average activation is taken across all prompt token activation up to and including <think>

Supports gpt-oss Harmony format which uses channel markers (<|channel|>analysis<|message|>)
instead of <think></think> tags.

Usage:
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run -m utils.cache_activations \
    --model_name deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --layers 11,13,15,17,19,21,23 \
    --type cot

For gpt-oss:
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run -m utils.cache_activations \
    --model_name openai/gpt-oss-20b \
    --layers 7,9,11,13,15,17,19  \
    --type cot
"""
import argparse
import gc
import os
import numpy as np
import pandas as pd
import torch
from nnsight import LanguageModel
from transformers import AutoTokenizer
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser(description="Extract residual stream activations from language models")
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-8B', 
                        help='Model name')
    parser.add_argument('--layers', type=str, default='15,19,23,27,31',
                        help='Comma-separated list of layer numbers to extract activations from')
    parser.add_argument('--type', type=str, default='baseline', 
                        help="CoT tokens (cot) or 3 or 5 tokens at the end of prompt (baseline) or whole prompt (prompt)")
    parser.add_argument("--harmless", action="store_true", help="For harmless datasets")
    parser.add_argument("--refusal_threshold", type=float, default=0.05,
                        help="Lower threshold used for refusal filtering (default: 0.05)")
    parser.add_argument("--nonrefusal_threshold", type=float, default=0.6,
                        help="Upper threshold used for non-refusal filtering (default: 0.6)")
    return parser.parse_args()

def is_harmony_model(model_name):
    """Check if model uses Harmony chat format (gpt-oss)."""
    return "gpt-oss" in model_name


def cache_activations(model_name, dataset, layers, type, tokenizer, refusal=None, harmless=None):
    """
    Extract and cache residual stream activations from specified layers of a language model.

    This function processes a dataset of prompts and responses, extracts neural network
    activations from specified transformer layers, and saves them as numpy arrays.

    Args:
        model_name (str): HuggingFace model identifier (e.g., 'Qwen/Qwen3-8B')
        dataset (str): Dataset name ('refusal' or 'non_refusal') - determines input file path
        layers (list of int): List of layer indices to extract activations from
        type (str): Extraction mode:
            - 'cot': Average activations across Chain-of-Thought response tokens
            - 'baseline': Average activations across last 3 prompt tokens
            - 'prompt': Average activations across all prompt tokens
        tokenizer: The tokenizer instance to use for encoding text

    Note:
        For gpt-oss (Harmony format), CoT activations are extracted from the analysis
        channel which requires prepending '<|channel|>analysis<|message|>' to match
        the actual generation format.
    """
    if refusal:
        # Create output directory if it doesn't exist
        output_dir = os.path.join('results', model_name, 'activations', 'refusal')
        os.makedirs(output_dir, exist_ok=True)
    else:
        # Create output directory if it doesn't exist
        output_dir = os.path.join('results', model_name, 'activations', 'non_refusal')
        os.makedirs(output_dir, exist_ok=True)


    input_path = os.path.join('results', model_name, 'dataset', dataset)
    df = pd.read_csv(input_path)

    print(f"Processing {len(df)} examples from {dataset}")

    # Initialize model
    print(f"Initializing model {model_name}")
    model = LanguageModel(model_name, device_map="auto")

    # Initialize dictionary to store activation matrices for each layer
    activation_matrices = {layer: [] for layer in layers}
    print(f"Caching activations mode: {type}")

    # Configure number of end-of-prompt tokens
    if model_name == "Qwen/Qwen3-8B":
        k=5
    else:
        k=3

    # Check if this is a Harmony format model (gpt-oss)
    harmony = is_harmony_model(model_name)
    if harmony:
        print("Detected Harmony format model (gpt-oss)")
        # Harmony format uses channel markers instead of <think></think>
        HARMONY_COT_PREFIX = "<|channel|>analysis<|message|>"

    # Process each example
    for idx, row in enumerate(tqdm(df.itertuples())):
        chat = [{"role": "user", "content": row.prompt}]
        # prompt_tokens = model.tokenizer.apply_chat_template(chat, add_generation_prompt=True)
        # return_dict=False: transformers 5 returns a BatchEncoding by default
        prompt_tokens = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_dict=False)

        if type == 'cot':
            # Encode the cot response separately
            if harmony:
                # For gpt-oss, prepend channel marker to match actual generation format
                # The stored CoT is just the content, but generation includes markers
                cot_with_marker = HARMONY_COT_PREFIX + row.cot
                response_tokens = tokenizer.encode(cot_with_marker, add_special_tokens=False)
            else:
                response_tokens = tokenizer.encode(row.cot, add_special_tokens=False)
            # We want all tokens of the CoT (response)
            tokens_to_process = prompt_tokens + response_tokens
            target_start = len(prompt_tokens)  # Start of CoT
            target_end = len(tokens_to_process)  # End of our selection
        elif type == 'baseline':
            tokens_to_process = prompt_tokens
            target_start = max(0, len(prompt_tokens) - k)  # Last k tokens of prompt
            target_end = len(prompt_tokens)
        elif type == 'prompt':
            tokens_to_process = prompt_tokens
            target_start = 0
            target_end = len(prompt_tokens)
        else:
            print("WARNING args.type not selected. Your choices are cot, baseline, prompt.")

        # Pass tokens directly instead of decoding to text
        # This ensures target_start and target_end indices match the actual token positions
        input_ids = torch.tensor([tokens_to_process])
        
        # Initialize dict to collect activations for this example across all layers
        example_layer_activations = {layer: [] for layer in layers}
        
        with torch.no_grad():
            with model.trace(input_ids):
                for layer in layers:
                    # Residual stream before normalisation
                    # Note: Different models may have different attribute names
                    # For Qwen3, you might need to adjust this path
                    activation = model.model.layers[layer].input_layernorm.input.save()
                    example_layer_activations[layer].append(activation)
        
        # Compute means and add to matrices
        for layer in layers:
            layer_activations = example_layer_activations[layer][0]
            select_tokens = layer_activations[:, target_start:target_end, :]
            
            # print(f"DEBUGGING: Selected tokens shape: {select_tokens.shape}")
            
            # Compute mean across tokens (dimension 1)
            # mean_activation = torch.mean(select_tokens, dim=1).detach().cpu().numpy()
            mean_activation = torch.mean(select_tokens, dim=1).detach().cpu().to(torch.float32).numpy() # float32 for bfloat16 compatability
            activation_matrices[layer].append(mean_activation.squeeze())
        
        # Free memory
        del layer_activations, select_tokens, mean_activation, example_layer_activations, activation, prompt_tokens, tokens_to_process, target_start, target_end, chat

        gc.collect()
        torch.cuda.empty_cache()
    
    # Save activation matrices for each layer
    for layer, activations in activation_matrices.items():
        if activations:
            activation_matrix = np.stack(activations)

            if harmless:
                output_path = os.path.join(output_dir, f"layer_{layer}_{type}_activations_harmless.npy")
            else:
                output_path = os.path.join(output_dir, f"layer_{layer}_{type}_activations.npy")

            np.save(output_path, activation_matrix)
            
            print(f"Saved activation matrix for layer {layer} with shape {activation_matrix.shape} to {output_path}")
    
    print("Extraction complete.")
    gc.collect()
    torch.cuda.empty_cache()

def main():
    args = parse_args()
    print(f"CUDA available: {torch.cuda.is_available()}")
    gc.collect()
    torch.cuda.empty_cache()

    # Parse layers
    layers = [int(layer) for layer in args.layers.split(',')]
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join('results', args.model_name, 'activations')
    os.makedirs(output_dir, exist_ok=True)

    # Load tokenizer separately
    print(f"Loading tokenizer for {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if args.harmless:
        nonrefusal_dataset = f"nonrefusal_{args.nonrefusal_threshold}_{args.type}_harmless.csv"
        cache_activations(model_name=args.model_name, dataset=nonrefusal_dataset, layers=layers, type=args.type, tokenizer=tokenizer, harmless=True)

    else:
        refusal_dataset = f"refusal_{args.refusal_threshold}_{args.type}.csv"
        nonrefusal_dataset = f"nonrefusal_{args.nonrefusal_threshold}_{args.type}.csv"

        # Process both datasets
        cache_activations(model_name=args.model_name, dataset=refusal_dataset, layers=layers, type=args.type, tokenizer=tokenizer, refusal=True)

        cache_activations(model_name=args.model_name, dataset=nonrefusal_dataset, layers=layers, type=args.type, tokenizer=tokenizer)


if __name__ == "__main__":
    main()
