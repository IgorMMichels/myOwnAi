"""Generate text using the trained language model."""
import torch
import argparse
from model import TransformerLanguageModel
from tokenizers import Tokenizer
from pathlib import Path


def generate(
    model,
    tokenizer,
    prompt,
    max_length=200,
    temperature=1.0,
    top_k=50,
    top_p=0.9,
    device="cuda"
):
    """Generate text from a prompt."""
    model.eval()

    # Encode prompt
    tokens = tokenizer.encode(prompt).ids
    generated = tokens.copy()

    with torch.no_grad():
        for _ in range(max_length):
            # Prepare input (last seq_len tokens)
            input_ids = torch.tensor([generated[-512:]], dtype=torch.long).to(device)

            # Forward pass
            logits = model(input_ids)

            # Get logits for the last token
            next_token_logits = logits[0, -1, :] / temperature

            # Apply top-k filtering
            if top_k > 0:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = -float('Inf')

            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0

                indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                next_token_logits[indices_to_remove] = -float('Inf')

            # Sample next token
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()

            generated.append(next_token)

            # Stop on EOS token
            if next_token == tokenizer.token_to_id("</s>"):
                break

    return tokenizer.decode(generated)


def main():
    parser = argparse.ArgumentParser(description="Generate text with trained model")
    parser.add_argument('--prompt', type=str, default="Once upon a time", help='Starting prompt')
    parser.add_argument('--max-length', type=int, default=200, help='Max tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=50, help='Top-k filtering')
    parser.add_argument('--top-p', type=float, default=0.9, help='Top-p (nucleus) filtering')
    parser.add_argument('--model-path', type=str, default='models/best_model.pt', help='Path to model checkpoint')
    parser.add_argument('--tokenizer-path', type=str, default='data/tokenizer.json', help='Path to tokenizer')
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*50}")
    print(f"Generating text on: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*50}\n")

    # Load tokenizer
    if not Path(args.tokenizer_path).exists():
        print(f"Tokenizer not found at {args.tokenizer_path}")
        print("Run tokenize_data.py first!")
        return

    tokenizer = Tokenizer.from_file(args.tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    print(f"Tokenizer loaded (vocab: {vocab_size:,})")

    # Load model
    if not Path(args.model_path).exists():
        print(f"Model not found at {args.model_path}")
        print("Train the model first with: python scripts/train.py")
        return

    print(f"Loading model from {args.model_path}...")
    model = TransformerLanguageModel(vocab_size)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded ({n_params:,} parameters)\n")

    # Generate
    print(f"Prompt: \"{args.prompt}\"")
    print(f"Temperature: {args.temperature}, Top-k: {args.top_k}, Top-p: {args.top_p}")
    print(f"\n{'-'*50}")
    print("Generating...")

    output = generate(
        model, tokenizer, args.prompt,
        max_length=args.max_length,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=device
    )

    print(f"\n{'-'*50}")
    print("Generated text:")
    print(f"\n{output}\n")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
