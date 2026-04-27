"""Train a BPE tokenizer on your text data."""
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from pathlib import Path

def train_tokenizer(text_files, vocab_size=50000):
    """Train a BPE tokenizer on your text data."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<pad>", "<s>", "</s>", "<unk>", "<mask>"]
    )

    tokenizer.train(files=text_files, trainer=trainer)
    tokenizer.save("data/tokenizer.json")
    print(f"Tokenizer saved with vocab size: {tokenizer.get_vocab_size()}")


if __name__ == "__main__":
    text_files = [str(f) for f in Path("data").glob("*.txt")]
    if not text_files:
        print("No .txt files found in data/. Please add training data.")
    else:
        train_tokenizer(text_files)
