"""Quick test to verify the setup works."""
import torch
import sys

def test_setup():
    print("="*50)
    print("Language Model Training Setup - Verification")
    print("="*50 + "\n")

    # 1. Check PyTorch
    print("[1] PyTorch")
    print(f"   Version: {torch.__version__}")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   GPU memory: {gpu_mem:.2f} GB")
    print()

    # 2. Check other packages
    print("[2] Required Libraries")
    try:
        import transformers
        print(f"   [OK] Transformers: {transformers.__version__}")
    except ImportError:
        print("   [MISSING] Transformers not installed")

    try:
        import datasets
        print(f"   [OK] Datasets: {datasets.__version__}")
    except ImportError:
        print("   [MISSING] Datasets not installed")

    try:
        import tokenizers
        print(f"   [OK] Tokenizers: {tokenizers.__version__}")
    except ImportError:
        print("   [MISSING] Tokenizers not installed")

    try:
        import numpy
        print(f"   [OK] NumPy: {numpy.__version__}")
    except ImportError:
        print("   [MISSING] NumPy not installed")

    try:
        import matplotlib
        print(f"   [OK] Matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("   [MISSING] Matplotlib not installed")

    try:
        import tqdm
        print(f"   [OK] tqdm: {tqdm.__version__}")
    except ImportError:
        print("   [MISSING] tqdm not installed")
    print()

    # 3. Check project structure
    print("[3] Project Structure")
    from pathlib import Path

    dirs = ['data', 'models', 'scripts', 'checkpoints']
    for d in dirs:
        exists = "[OK]" if Path(d).exists() else "[MISSING]"
        print(f"   {exists} {d}/")

    scripts_list = ['tokenize_data.py', 'dataset.py', 'model.py', 'train.py', 'generate.py']
    for s in scripts_list:
        path = Path('scripts') / s
        exists = "[OK]" if path.exists() else "[MISSING]"
        print(f"   {exists} scripts/{s}")
    print()

    # 4. Quick model test
    print("[4] Model Test")
    try:
        from model import TransformerLanguageModel, create_model
        vocab_size = 1000
        model = create_model(vocab_size, device="cpu")
        x = torch.randint(0, vocab_size, (2, 64))
        y = model(x)
        print(f"   [OK] Model created successfully")
        print(f"   [OK] Forward pass works: input {x.shape} -> output {y.shape}")

        n_params = sum(p.numel() for p in model.parameters())
        print(f"   [OK] Parameters: {n_params:,}")
    except Exception as e:
        print(f"   [FAIL] Model test failed: {e}")
    print()

    print("="*50)
    print("Setup verification complete!")
    print("="*50)

    # Return success
    return 0


if __name__ == "__main__":
    sys.exit(test_setup())
