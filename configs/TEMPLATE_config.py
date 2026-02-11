"""
TEMPLATE Configuration File

Copy this file and customize for YOUR model and dataset!

Usage:
    1. Copy this file: cp TEMPLATE_config.py my_model_config.py
    2. Replace MODEL_CLASS, get_data_loaders(), etc. with your own
    3. Run: python client_generic.py --config configs/my_model_config.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from framework_adapters import PyTorchAdapter


# ============================================
# 1. MODEL CONFIGURATION (REQUIRED!)
# ============================================

# Replace with YOUR model class
# Examples:
#   - from model import Net
#   - from torchvision.models import resnet50
#   - from transformers import BertForSequenceClassification
#   - from my_models import MyCustomModel

# TODO: Import your model here!
# from your_module import YourModel

MODEL_CLASS = None  # TODO: Replace with your model class (e.g., Net, resnet50, YourModel)

MODEL_KWARGS = {
    # TODO: Add parameters your model needs
    # Examples:
    #   'input_size': 784,
    #   'hidden_size': 128,
    #   'num_classes': 10
    #
    #   'num_classes': 1000  # For ImageNet
    #
    #   'pretrained': True   # For torchvision models
}


# ============================================
# 2. DATA LOADING (REQUIRED!)
# ============================================

def get_data_loaders(client_id):
    """
    Load training and test data for this client
    
    Args:
        client_id: Integer identifying which client (0, 1, 2, ...)
                   Use this to split data among clients
    
    Returns:
        train_loader: PyTorch DataLoader for training
        test_loader: PyTorch DataLoader for testing
    
    Examples:
        # MNIST:
        trainset = datasets.MNIST("./data", train=True, download=True)
        
        # ImageFolder (for custom images):
        trainset = ImageFolder(f"./data/client_{client_id}/train")
        
        # Custom dataset:
        trainset = MyCustomDataset(root=f"./data/client_{client_id}")
    """
    
    # TODO: Replace with YOUR data loading code!
    
    # Example 1: MNIST
    # from torchvision import datasets, transforms
    # transform = transforms.Compose([
    #     transforms.ToTensor(),
    #     transforms.Normalize((0.1307,), (0.3081,))
    # ])
    # trainset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    # testset = datasets.MNIST("./data", train=False, download=True, transform=transform)
    
    # Example 2: Image Folder (Face Detection, etc.)
    # from torchvision.datasets import ImageFolder
    # trainset = ImageFolder(
    #     root=f"./data/client_{client_id}/train",
    #     transform=transforms.Compose([
    #         transforms.Resize((224, 224)),
    #         transforms.ToTensor(),
    #         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    #     ])
    # )
    
    # Example 3: Custom Dataset
    # from my_datasets import MyDataset
    # trainset = MyDataset(root=f"./data/client_{client_id}", split='train')
    # testset = MyDataset(root=f"./data/client_{client_id}", split='test')
    
    
    # TODO: Uncomment and customize one of the examples above!
    raise NotImplementedError("Please implement get_data_loaders() for your dataset!")
    
    
    # Split data for this client (if needed)
    # Option 1: Data already split by client_id folder
    # Option 2: Split indices
    # if client_id == 0:
    #     train_indices = range(0, len(trainset) // 2)
    # else:
    #     train_indices = range(len(trainset) // 2, len(trainset))
    # train_subset = Subset(trainset, train_indices)
    
    
    # Create data loaders
    train_loader = DataLoader(
        trainset,  # or train_subset
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2  # Adjust based on your system
    )
    
    test_loader = DataLoader(
        testset,  # or test_subset
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2
    )
    
    return train_loader, test_loader


# ============================================
# 3. FRAMEWORK ADAPTER (OPTIONAL)
# ============================================

# For PyTorch models (most common)
WRAPPER_CLASS = PyTorchAdapter
WRAPPER_KWARGS = {
    'device': 'cuda'  # or 'cpu' if no GPU
}

# For TensorFlow models:
# from framework_adapters import TensorFlowAdapter
# WRAPPER_CLASS = TensorFlowAdapter
# WRAPPER_KWARGS = {}

# For Scikit-learn models:
# from framework_adapters import SklearnAdapter
# WRAPPER_CLASS = SklearnAdapter
# WRAPPER_KWARGS = {}


# ============================================
# 4. TRAINING CONFIGURATION (REQUIRED!)
# ============================================

# Optimizer
# Common choices:
#   - optim.SGD (good for CNNs)
#   - optim.Adam (good for general use)
#   - optim.AdamW (good for transformers)

OPTIMIZER_CLASS = optim.SGD  # TODO: Choose your optimizer

OPTIMIZER_KWARGS = {
    'lr': 0.01,           # Learning rate - adjust as needed!
    'momentum': 0.9,      # For SGD
    # 'weight_decay': 0.0001,  # L2 regularization (optional)
}

# For Adam:
# OPTIMIZER_CLASS = optim.Adam
# OPTIMIZER_KWARGS = {
#     'lr': 0.001,
#     'betas': (0.9, 0.999),
#     'weight_decay': 0.0001
# }

# For AdamW (transformers):
# OPTIMIZER_CLASS = optim.AdamW
# OPTIMIZER_KWARGS = {
#     'lr': 2e-5,
#     'betas': (0.9, 0.999),
#     'weight_decay': 0.01
# }


# Loss Function
# Common choices:
#   - nn.CrossEntropyLoss() for classification
#   - nn.MSELoss() for regression
#   - nn.BCEWithLogitsLoss() for multi-label classification
#   - Custom loss for object detection, etc.

CRITERION = nn.CrossEntropyLoss()  # TODO: Choose your loss function

# For regression:
# CRITERION = nn.MSELoss()

# For multi-label:
# CRITERION = nn.BCEWithLogitsLoss()

# Custom loss:
# from my_losses import MyCustomLoss
# CRITERION = MyCustomLoss()


# Training Settings
EPOCHS_PER_ROUND = 3   # How many epochs to train per FL round
BATCH_SIZE = 32        # Batch size for training


# ============================================
# DONE!
# ============================================

# Now run:
#   python client_generic.py --config configs/your_config.py --initial-model your_model.pth


# ============================================
# QUICK EXAMPLES FOR COMMON USE CASES
# ============================================

# Example 1: Face Detection with ResNet
# ────────────────────────────────────
# from torchvision.models import resnet50
# MODEL_CLASS = resnet50
# MODEL_KWARGS = {'num_classes': 2}  # Face vs No-Face
# 
# def get_data_loaders(client_id):
#     trainset = ImageFolder(f"./data/faces/client_{client_id}/train")
#     ...

# Example 2: Object Detection with YOLO
# ────────────────────────────────────
# from models.yolo import YOLOv5
# MODEL_CLASS = YOLOv5
# MODEL_KWARGS = {'num_classes': 80}
# CRITERION = YOLOLoss()

# Example 3: Medical Imaging
# ────────────────────────────────────
# from torchvision.models import densenet121
# MODEL_CLASS = densenet121
# MODEL_KWARGS = {'num_classes': 14}  # 14 diseases
# 
# def get_data_loaders(client_id):
#     trainset = MyXRayDataset(f"./data/hospital_{client_id}")
#     ...

# Example 4: NLP with BERT
# ────────────────────────────────────
# from transformers import BertForSequenceClassification
# MODEL_CLASS = BertForSequenceClassification.from_pretrained
# MODEL_KWARGS = {'pretrained_model_name_or_path': 'bert-base-uncased', 'num_labels': 3}
# OPTIMIZER_CLASS = optim.AdamW
# OPTIMIZER_KWARGS = {'lr': 2e-5}



