"""
Build an orthogonalised (abliterated) model from a refusal direction that is already saved
in results/{model_name}/refusal_dir/. Use this when the cached activations are not on disk:
interventions/create_ortho_model.py needs them to compute the direction again.

The weight orthogonalisation is the same code as interventions/create_ortho_model.py, and
the model is saved to the same path: results/{model_name}/ortho_model_{type}_layer_{layer}.

uv run -m interventions.ortho_from_direction \
    --model_name deepseek-ai/DeepSeek-R1-Distill-Llama-8B --type cot --layer 17
"""

import argparse
import os

import torch

from interventions.create_ortho_model import load_model, orthogonalize_model_weights


def parse_args():
    parser = argparse.ArgumentParser(description="Build an ortho model from a saved refusal direction")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--type", type=str, default="cot")
    parser.add_argument("--layer", type=int, default=17)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    base = os.path.join("results", args.model_name)
    direction_path = os.path.join(base, "refusal_dir", f"refusal_dir_{args.type}_layer_{args.layer}.pt")
    output_dir = os.path.join(base, f"ortho_model_{args.type}_layer_{args.layer}")
    if os.path.exists(os.path.join(output_dir, "config.json")):
        print(f"Ortho model already exists at {output_dir}")
        return

    model, tokenizer = load_model(args.model_name, args.device)
    direction = torch.load(direction_path, map_location=args.device)
    direction = direction.to(dtype=model.dtype)
    direction = direction / direction.norm()
    print(f"Direction: {direction_path}, shape {tuple(direction.shape)}")

    probe = model.model.layers[args.layer].self_attn.o_proj.weight.data
    before = torch.matmul(direction, probe).float().abs().max().item()
    model = orthogonalize_model_weights(model, direction)
    probe = model.model.layers[args.layer].self_attn.o_proj.weight.data
    after = torch.matmul(direction, probe).float().abs().max().item()
    print(f"Largest write along the direction at layer {args.layer} (attention): {before:.4f} -> {after:.6f}")

    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved ortho model to {output_dir}")


if __name__ == "__main__":
    main()
