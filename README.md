# Language Model Training from Scratch

Train a language model from scratch using PyTorch with CUDA GPU acceleration.

## Environment

| Component | Version |
|-----------|---------|
| Python | 3.13.10 |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| Transformers | 5.6.2 |
| Datasets | 4.8.0 |
| Tokenizers | 0.22.2 |
| NumPy | 2.4.4 |
| Matplotlib | 3.10.6 |
| tqdm | 4.67.3 |

## Project Structure

```
myOwnAi/
├── data/           # Raw and processed datasets
├── models/         # Saved model checkpoints
├── scripts/        # Training and evaluation scripts
├── checkpoints/    # Training checkpoints
├── venv/           # Python virtual environment
├── requirements.txt # Pinned dependencies
└── README.md
```

## Setup

The environment is already set up. To activate:

```powershell
.\venv\Scripts\Activate.ps1
```

To verify CUDA is working:

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Tutorial: Training a Language Model from Scratch

### Step 1: Prepare Your Data

Place your training text in `data/` as `.txt` files:

```powershell
# Example: download sample data
# Place your text files in data/train.txt
```

### Step 2: Tokenize the Data

Create a script to tokenize your text data:

```python
# scripts/tokenize_data.py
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
    text_files = list(Path("data").glob("*.txt"))
    train_tokenizer([str(f) for f in text_files])
```

### Step 3: Create a Dataset Class

```python
# scripts/dataset.py
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer
import numpy as np

class LanguageModelDataset(Dataset):
    def __init__(self, data_path, tokenizer_path, seq_length=512):
        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        with open(data_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        # Tokenize
        encoded = self.tokenizer.encode(text)
        self.tokens = encoded.ids
        
        self.seq_length = seq_length
        
    def __len__(self):
        return max(0, len(self.tokens) - self.seq_length)
    
    def __getitem__(self, idx):
        chunk = self.tokens[idx:idx + self.seq_length + 1]
        return {
            'input_ids': torch.tensor(chunk[:-1], dtype=torch.long),
            'labels': torch.tensor(chunk[1:], dtype=torch.long)
        }
```

### Step 4: Define the Model Architecture

```python
# scripts/model.py
import torch
import torch.nn as nn
import math

class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, n_layers=6, max_seq_len=512):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Output head
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        
        # Embeddings
        token_emb = self.token_embedding(input_ids)
        pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        pos_emb = self.position_embedding(pos_ids)
        
        x = token_emb + pos_emb
        
        # Transformer
        x = self.transformer(x)
        x = self.ln_f(x)
        
        # Output logits
        logits = self.lm_head(x)
        
        return logits

def create_model(vocab_size, device="cuda"):
    model = TransformerLanguageModel(vocab_size)
    return model.to(device)
```

### Step 5: Training Loop

```python
# scripts/train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import LanguageModelDataset
from model import create_model
from tokenizers import Tokenizer
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

def train():
    # Config
    BATCH_SIZE = 32
    LEARNING_RATE = 3e-4
    EPOCHS = 10
    SEQ_LENGTH = 512
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Training on: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load tokenizer
    tokenizer = Tokenizer.from_file("data/tokenizer.json")
    vocab_size = tokenizer.get_vocab_size()
    
    # Create dataset
    dataset = LanguageModelDataset(
        "data/train.txt",
        "data/tokenizer.json",
        seq_length=SEQ_LENGTH
    )
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # Create model
    model = create_model(vocab_size, DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in pbar:
            input_ids = batch['input_ids'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(input_ids)
            
            loss = criterion(logits.view(-1, vocab_size), labels.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(dataloader)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(checkpoint, f"checkpoints/checkpoint_epoch_{epoch+1}.pt")
    
    # Plot training loss
    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.savefig("checkpoints/training_loss.png")
    plt.show()
    
    # Save final model
    torch.save(model.state_dict(), "models/final_model.pt")
    print("Training complete! Model saved to models/final_model.pt")

if __name__ == "__main__":
    train()
```

### Step 6: Generate Text

```python
# scripts/generate.py
import torch
from model import TransformerLanguageModel
from tokenizers import Tokenizer

def generate_text(model, tokenizer, prompt, max_length=200, temperature=1.0):
    model.eval()
    tokens = tokenizer.encode(prompt).ids
    
    with torch.no_grad():
        for _ in range(max_length):
            input_ids = torch.tensor([tokens[-512:]]).to(next(model.parameters()).device)
            logits = model(input_ids)
            logits = logits[0, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1).item()
            tokens.append(next_token)
            
            if next_token == tokenizer.token_to_id("<eos>"):
                break
    
    return tokenizer.decode(tokens)

def main():
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load tokenizer and model
    tokenizer = Tokenizer.from_file("data/tokenizer.json")
    model = TransformerLanguageModel(tokenizer.get_vocab_size())
    model.load_state_dict(torch.load("models/final_model.pt", map_location=DEVICE))
    model = model.to(DEVICE)
    
    # Generate
    prompt = "Once upon a time"
    output = generate_text(model, tokenizer, prompt)
    print(f"Generated: {output}")

if __name__ == "__main__":
    main()
```

## Quick Start

```powershell
# Activate environment
.\venv\Scripts\Activate.ps1

# 1. Place your training data in data/train.txt

# 2. Train tokenizer
python scripts/tokenize_data.py

# 3. Train the model
python scripts/train.py

# 4. Generate text
python scripts/generate.py
```

## Notes

- Adjust `d_model`, `n_heads`, and `n_layers` in `model.py` based on your GPU memory
- RTX 3050 (6GB): Use `d_model=512`, `n_layers=6`, `batch_size=16`
- Monitor GPU memory: `nvidia-smi`
- Use gradient accumulation for larger effective batch sizes
