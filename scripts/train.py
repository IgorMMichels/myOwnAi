"""Training loop for the language model."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import LanguageModelDataset, create_dataset
from model import create_model
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import argparse


def train_epoch(model, dataloader, optimizer, criterion, device, clip_grad=1.0):
    """Run one training epoch."""
    model.train()
    total_loss = 0.0
    n_batches = len(dataloader)

    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        logits = model(input_ids)

        # Compute loss
        loss = criterion(logits.view(-1, model.vocab_size), labels.view(-1))
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return total_loss / n_batches


def validate(model, dataloader, criterion, device):
    """Run validation."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)

            logits = model(input_ids)
            loss = criterion(logits.view(-1, model.vocab_size), labels.view(-1))
            total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    parser = argparse.ArgumentParser(description="Train a language model from scratch")
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size (reduce for 6GB GPU)')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=3e-4, help='Learning rate')
    parser.add_argument('--seq-length', type=int, default=512, help='Sequence length')
    parser.add_argument('--d-model', type=int, default=512, help='Model dimension')
    parser.add_argument('--n-layers', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--n-heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--save-dir', type=str, default='models', help='Model save directory')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint directory')
    args = parser.parse_args()

    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*50}")
    print(f"Training on: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    print(f"{'='*50}\n")

    # Create dataset
    print("Loading dataset...")
    dataset = create_dataset(
        data_dir=args.data_dir,
        tokenizer_path="data/tokenizer.json",
        seq_length=args.seq_length
    )

    # Split into train/val (90/10)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # Load tokenizer for vocab size
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file("data/tokenizer.json")
    vocab_size = tokenizer.get_vocab_size()
    print(f"Vocabulary size: {vocab_size:,}")

    # Create model
    print("Creating model...")
    model = create_model(
        vocab_size=vocab_size,
        device=device,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Train
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    losses = {'train': [], 'val': []}
    best_val_loss = float('inf')

    print(f"\nStarting training for {args.epochs} epochs...\n")

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        losses['train'].append(train_loss)

        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        losses['val'].append(val_loss)

        # Update learning rate
        scheduler.step()

        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
        }
        torch.save(checkpoint, f"{args.checkpoint_dir}/checkpoint_epoch_{epoch}.pt")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"{args.save_dir}/best_model.pt")
            print(f"  ✓ Saved best model (val_loss: {val_loss:.4f})")

        print()

    # Save final model
    torch.save(model.state_dict(), f"{args.save_dir}/final_model.pt")
    print(f"Final model saved to {args.save_dir}/final_model.pt")

    # Plot training history
    plt.figure(figsize=(10, 5))
    plt.plot(losses['train'], label='Train Loss')
    plt.plot(losses['val'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{args.checkpoint_dir}/training_history.png", dpi=150)
    print(f"Training plot saved to {args.checkpoint_dir}/training_history.png")
    plt.show()


if __name__ == "__main__":
    train()
