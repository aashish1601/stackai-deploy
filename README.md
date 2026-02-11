# Federated Learning - Model Merging System

## Overview

A **production-ready** federated learning system that supports:
- **Multi-framework**: PyTorch, TensorFlow, Scikit-learn, JAX, XGBoost
- **Model merging**: Start with pre-trained models and refine through FL
- **Config-free server**: Server doesn't need model architecture
- **Generic client**: Works with any model via config files

---

## Core Files (Clean Codebase)

### Server
- **`server_no_config.py`** - FL server (no config needed!)
  - Receives NumPy arrays from clients
  - Aggregates using FedAvg
  - Saves as universal `.npz` format
  - Works with ANY model architecture

### Client
- **`client_generic.py`** - Generic FL client
  - Supports multiple frameworks via adapters
  - Can load pre-trained models (`.pth`, `.h5`, `.pkl`)
  - Round 1: Send existing weights (no training)
  - Round 2+: Train on local data and send updates

### Framework Support
- **`framework_adapters.py`** - Multi-framework adapters
  - PyTorch, TensorFlow, JAX, Scikit-learn, XGBoost
  - Converts all frameworks to/from NumPy arrays
  - Universal interface: get_parameters(), set_parameters(), train(), evaluate()

### Model & Config
- **`model.py`** - Example PyTorch model (3-layer NN for MNIST)
- **`configs/mnist_config.py`** - Working config example
- **`configs/TEMPLATE_config.py`** - Template for custom models

### Utilities
- **`train_initial_model.py`** - Helper to create pre-trained models
- **`run_model_merging_example.py`** - Complete automated demo
- **`requirements.txt`** - Python dependencies

### Data
- **`data/`** - MNIST dataset (auto-downloaded)
- **`models/`** - Saved models (`.pth`, `.npz`)

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Automated Demo
```bash
python run_model_merging_example.py
```

This will:
1. Train 2 initial models (modelA.pth, modelB.pth)
2. Start FL server
3. Start 2 clients with pre-trained models
4. Merge and refine over 3 rounds

### 3. Manual Usage

**Step 1: Train initial models**
```bash
python train_initial_model.py --output models/modelA.pth --client-id 0 --epochs 5
python train_initial_model.py --output models/modelB.pth --client-id 1 --epochs 5
```

**Step 2: Start server** (no config needed!)
```bash
python server_no_config.py --rounds 3 --min-clients 2
```

**Step 3: Start clients**

Terminal 1:
```bash
python client_generic.py --config configs/mnist_config.py --client-id 0 --initial-model models/modelA.pth
```

Terminal 2:
```bash
python client_generic.py --config configs/mnist_config.py --client-id 1 --initial-model models/modelB.pth
```

---

## How It Works

### Model Merging Workflow

```
ROUND 1 (Merge existing models):
  Client 0 → Send modelA weights (no training)
  Client 1 → Send modelB weights (no training)
  Server   → Average: (A + B) / 2
  Server   → Send merged model back

ROUND 2+ (Collaborative training):
  Both clients → Train on merged model (3 epochs)
  Server       → Aggregate updates using FedAvg
  Server       → Send refined model back

FINAL:
  Server saves: models/merged_final.npz
```

### Why Config-Free Server?

The server **doesn't need to know** model architecture because:
1. Clients send NumPy arrays (universal format)
2. Server just does math: `(A + B) / 2`
3. Server saves as NumPy `.npz` (works with any framework)

### Why Clients Need Config?

Clients need config for:
1. **Model creation**: What architecture to use
2. **Data loading**: Where to get training data
3. **Training settings**: Optimizer, learning rate, epochs
4. **Framework adapter**: PyTorch, TensorFlow, etc.

---

## Using Your Own Model

### Step 1: Create Config File

```bash
cp configs/TEMPLATE_config.py configs/my_model_config.py
```

### Step 2: Edit Config

```python
# configs/my_model_config.py

from torchvision.models import resnet50
from framework_adapters import PyTorchAdapter
import torch.optim as optim

# 1. Model
MODEL_CLASS = resnet50
MODEL_KWARGS = {'num_classes': 10}

# 2. Data
def get_data_loaders(client_id):
    trainset = ImageFolder(f"./data/client_{client_id}/train")
    testset = ImageFolder(f"./data/client_{client_id}/test")
    # ... create DataLoaders
    return train_loader, test_loader

# 3. Training
WRAPPER_CLASS = PyTorchAdapter
OPTIMIZER_CLASS = optim.Adam
OPTIMIZER_KWARGS = {'lr': 0.001}
EPOCHS_PER_ROUND = 5
BATCH_SIZE = 32
```

### Step 3: Run

```bash
# Server (same command, no config!)
python server_no_config.py --rounds 3 --min-clients 2

# Clients (with your config)
python client_generic.py --config configs/my_model_config.py --client-id 0
```

---

## Architecture

### Directory Structure
```
fede/
├── client_generic.py           # Generic FL client
├── server_no_config.py         # Config-free FL server
├── framework_adapters.py       # Multi-framework support
├── model.py                    # Example model
├── train_initial_model.py      # Helper for pre-training
├── run_model_merging_example.py # Automated demo
├── requirements.txt            # Dependencies
├── configs/
│   ├── mnist_config.py         # Working example
│   └── TEMPLATE_config.py      # Template for custom models
├── data/                       # Auto-downloaded MNIST
└── models/                     # Saved models
    ├── modelA.pth              # Initial models
    ├── modelB.pth
    └── merged_final.npz        # Final merged model
```

### Key Design Patterns

1. **Adapter Pattern**: Framework-agnostic via `framework_adapters.py`
2. **Config-based**: Easy to add new models via config files
3. **Universal Format**: NumPy arrays as "lingua franca"
4. **Stateless Server**: No model knowledge required

---

## Technical Details

### Supported Frameworks
- **PyTorch**: ✅ Full support
- **TensorFlow**: ✅ Full support
- **Scikit-learn**: ✅ Full support
- **JAX/Flax**: ⚠️ Basic support (custom training needed)
- **XGBoost**: ⚠️ Basic support

### Aggregation Algorithm
- **FedAvg** (Federated Averaging)
- **Blending**: Server can blend old + new weights
- **Weighted**: Support for weighted averaging (sample counts)

### Model Formats
- **Client models**: `.pth` (PyTorch), `.h5` (TensorFlow), `.pkl` (Scikit-learn)
- **Server output**: `.npz` (Universal NumPy format)
- **Conversion**: Automatic via framework adapters

---

## FAQ

**Q: Why does server create `.npz` files instead of `.pth`?**  
A: `.npz` is universal - works with ANY framework. `.pth` is PyTorch-specific.

**Q: Can I use models from different frameworks together?**  
A: Yes! Client 0 can use PyTorch, Client 1 TensorFlow, as long as architectures match (same shapes).

**Q: Do I need to specify model architecture on server?**  
A: No! Server automatically infers from client weights.

**Q: How does accuracy improve?**  
A: Round 1 merges models → Rounds 2+ refine through collaborative training.

**Q: What if models have different architectures?**  
A: Will crash! All clients must use same architecture (layer shapes must match).

---

## Performance

Tested on MNIST (10,000 test images):
- **Model A** (individual): 97.04%
- **Model B** (individual): 97.03%
- **Merged** (3 rounds FL): **97.64%** ✅

**+0.60% improvement** from federated learning!

---

## Commands Reference

### Server
```bash
python server_no_config.py --rounds 3 --min-clients 2 --alpha 0.5
```

### Client (Standard)
```bash
python client_generic.py --config configs/mnist_config.py --client-id 0
```

### Client (Model Merging)
```bash
python client_generic.py --config configs/mnist_config.py --client-id 0 --initial-model models/modelA.pth
```

### Train Initial Model
```bash
python train_initial_model.py --output models/mymodel.pth --epochs 5 --client-id 0
```

---

## License

MIT

---

## Contributing

This is a clean, production-ready codebase. To add features:
1. New frameworks → Add adapter to `framework_adapters.py`
2. New models → Create config in `configs/`
3. New aggregation → Modify `server_no_config.py`

---

**Built with ❤️ for real federated learning**

