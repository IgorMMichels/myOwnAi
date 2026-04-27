"""PyTorch Dataset for language model training."""
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer
from pathlib import Path


class LanguageModelDataset(Dataset):
    """Dataset for training a language model from raw text."""

    def __init__(self, data_path, tokenizer_path, seq_length=512):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

        # Load and tokenize all text
        all_tokens = []
        if isinstance(data_path, (list, tuple)):
            files = data_path
        else:
            files = [data_path]

        for fpath in files:
            with open(fpath, 'r', encoding='utf-8') as f:
                text = f.read()
            encoded = self.tokenizer.encode(text)
            all_tokens.extend(encoded.ids)

        self.tokens = all_tokens
        self.seq_length = seq_length

    def __len__(self):
        return max(0, len(self.tokens) - self.seq_length)

    def __getitem__(self, idx):
        chunk = self.tokens[idx:idx + self.seq_length + 1]
        return {
            'input_ids': torch.tensor(chunk[:-1], dtype=torch.long),
            'labels': torch.tensor(chunk[1:], dtype=torch.long)
        }


def create_dataset(data_dir="data", tokenizer_path="data/tokenizer.json", seq_length=512):
    """Create a dataset from all .txt files in data_dir."""
    txt_files = list(Path(data_dir).glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    dataset = LanguageModelDataset(
        [str(f) for f in txt_files],
        tokenizer_path,
        seq_length=seq_length
    )
    print(f"Dataset created with {len(dataset):,} samples")
    return dataset
