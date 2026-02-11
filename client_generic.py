#!/usr/bin/env python3
"""
Generic Federated Learning Client with Multi-Framework Support
Works with PyTorch, TensorFlow, Scikit-learn, JAX, XGBoost, and more!

Features:
- Framework-agnostic via adapter pattern
- Config-based model/data loading
- Automatic wrapper detection
- Backward compatible with PyTorch-only mode
"""

import flwr as fl
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import os
import importlib

class GenericClient(fl.client.NumPyClient):
    """
    Generic client that works with ANY model and dataset (multi-framework support!)
    
    NEW: Supports model merging workflow!
    - Load existing pre-trained models
    - Round 1: Just send existing weights (no training)
    - Round 2+: Train on local data and send updates
    
    Usage with Wrapper (recommended):
        client = GenericClient(
            model_class=YourModel,
            model_kwargs={'num_classes': 100},
            train_loader=your_train_loader,
            test_loader=your_test_loader,
            wrapper=PyTorchAdapter(),  # or TensorFlowAdapter(), etc.
            optimizer_class=optim.Adam,
            optimizer_kwargs={'lr': 0.001},
            initial_model_path='modelA.pth'  # NEW: Load existing model!
        )
    
    Usage without Wrapper (PyTorch-only, legacy):
        client = GenericClient(
            model_class=YourModel,
            model_kwargs={'num_classes': 100},
            train_loader=your_train_loader,
            test_loader=your_test_loader,
            wrapper=None  # Falls back to direct PyTorch
        )
    """
    
    def __init__(self, model_class, model_kwargs, train_loader, test_loader,
                 wrapper=None, optimizer_class=optim.SGD, optimizer_kwargs=None,
                 criterion=None, epochs_per_round=3, device=None, 
                 initial_model_path=None):
        
        # Store model info
        self.model_class = model_class
        self.model_kwargs = model_kwargs
        
        # ðŸ†• NEW: Support for loading existing pre-trained models
        self.initial_model_path = initial_model_path
        self.initial_parameters = None
        self.is_merge_mode = initial_model_path is not None
        self.current_round = 0  # Track which round we're in
        
        # Create or load model
        if self.is_merge_mode and initial_model_path:
            print(f"\nðŸ”„ MODEL MERGING MODE ENABLED")
            print(f"ðŸ“‚ Loading existing model from: {initial_model_path}")
            self.model = self._load_pretrained_model(initial_model_path, model_class, model_kwargs, wrapper)
            print(f"âœ… Pre-trained model loaded successfully!")
        else:
            print(f"\nðŸ“ TRAINING MODE (creating fresh model)")
            self.model = model_class(**model_kwargs)
        
        # Wrapper for multi-framework support
        self.wrapper = wrapper
        self.use_wrapper = wrapper is not None
        
        # Setup device (only for PyTorch without wrapper)
        if not self.use_wrapper:
            self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            self.device = getattr(wrapper, 'device', 'cpu')
        
        # Data loaders
        self.trainloader = train_loader
        self.testloader = test_loader
        
        # Training configuration
        self.optimizer_class = optimizer_class
        self.optimizer_kwargs = optimizer_kwargs or {'lr': 0.01}
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.epochs_per_round = epochs_per_round
        
        print(f"\nâœ… Client initialized:")
        print(f"   Model: {model_class.__name__}")
        print(f"   Framework: {type(wrapper).__name__ if wrapper else 'PyTorch (direct)'}")
        print(f"   Mode: {'ðŸ”„ MERGE (existing model)' if self.is_merge_mode else 'ðŸ“ TRAIN (fresh model)'}")
        if self.is_merge_mode:
            print(f"   Initial model: {initial_model_path}")
        print(f"   Training samples: {len(train_loader.dataset)}")
        print(f"   Test samples: {len(test_loader.dataset)}")
        print(f"   Device: {self.device}")
        print(f"   Optimizer: {optimizer_class.__name__}")
        print(f"   Epochs per round: {epochs_per_round}")
    
    def _load_pretrained_model(self, model_path, model_class, model_kwargs, wrapper):
        """
        Load a pre-trained model from file (supports multiple frameworks)
        
        Supported formats:
        - PyTorch: .pth, .pt
        - TensorFlow: .h5, .keras
        - Scikit-learn: .pkl, .pickle
        """
        import os
        from pathlib import Path
        
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        extension = model_path.suffix.lower()
        
        # PyTorch models
        if extension in ['.pth', '.pt']:
            print(f"   Detected: PyTorch model")
            model = model_class(**model_kwargs)
            
            # Load state dict
            state_dict = torch.load(model_path, map_location='cpu')
            
            # Handle different save formats
            if isinstance(state_dict, dict) and 'state_dict' in state_dict:
                # Model saved with additional metadata
                state_dict = state_dict['state_dict']
            
            model.load_state_dict(state_dict, strict=True)
            
            # Store initial parameters for Round 1
            if wrapper:
                self.initial_parameters = wrapper.get_parameters(model)
            else:
                self.initial_parameters = [val.cpu().numpy() for val in model.state_dict().values()]
            
            return model
        
        # TensorFlow models
        elif extension in ['.h5', '.keras']:
            print(f"   Detected: TensorFlow model")
            try:
                import tensorflow as tf
                model = tf.keras.models.load_model(str(model_path))
                
                # Store initial parameters
                if wrapper:
                    self.initial_parameters = wrapper.get_parameters(model)
                else:
                    # Convert TF weights to numpy
                    self.initial_parameters = [w.numpy() for w in model.get_weights()]
                
                return model
            except ImportError:
                raise ImportError("TensorFlow not installed. Install with: pip install tensorflow")
        
        # Scikit-learn models
        elif extension in ['.pkl', '.pickle']:
            print(f"   Detected: Scikit-learn model")
            try:
                import pickle
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                
                # Store initial parameters
                if wrapper:
                    self.initial_parameters = wrapper.get_parameters(model)
                
                return model
            except ImportError:
                raise ImportError("Pickle not available")
        
        else:
            raise ValueError(f"Unsupported model format: {extension}. "
                           f"Supported: .pth, .pt (PyTorch), .h5, .keras (TensorFlow), "
                           f".pkl, .pickle (Scikit-learn)")
    
    def get_parameters(self, config):
        """Get model parameters as NumPy arrays (framework-agnostic!)"""
        if self.use_wrapper:
            # âœ… Use wrapper - works with ANY framework!
            return self.wrapper.get_parameters(self.model)
        else:
            # âŒ Direct PyTorch (legacy, for backward compatibility)
            return [val.cpu().numpy() for val in self.model.state_dict().values()]
    
    def set_parameters(self, parameters):
        """Set model parameters from NumPy arrays (framework-agnostic!)"""
        if self.use_wrapper:
            # âœ… Use wrapper - works with ANY framework!
            self.wrapper.set_parameters(self.model, parameters)
        else:
            # âŒ Direct PyTorch (legacy, for backward compatibility)
            params_dict = zip(self.model.state_dict().keys(), parameters)
            state_dict = {k: torch.tensor(v) for k, v in params_dict}
            self.model.load_state_dict(state_dict, strict=True)
    
    def fit(self, parameters, config):
        """
        Train the model (framework-agnostic!)
        
        NEW: Supports model merging workflow:
        - Round 1: Just send existing model weights (no training)
        - Round 2+: Train on local data
        """
        self.current_round += 1
        
        print("\n" + "="*70)
        print(f"ðŸ”„ ROUND {self.current_round}")
        print("="*70)
        
        # ðŸ†• MERGE MODE: Round 1 behavior
        if self.is_merge_mode and self.current_round == 1:
            print("ðŸ“¤ ROUND 1: Sending existing pre-trained model weights")
            print("   (No training this round - just merging existing models)")
            print("="*70)
            
            # Return initial parameters WITHOUT training
            return self.initial_parameters, len(self.trainloader.dataset), {
                "round": self.current_round,
                "mode": "merge_initial"
            }
        
        # ðŸ†• MERGE MODE: Round 2+ behavior OR Standard training mode
        print(f"ðŸ‹ï¸  {'ROUND ' + str(self.current_round) + ': Training on merged model' if self.is_merge_mode else 'Starting local training'}...")
        print("="*70)
        
        self.set_parameters(parameters)
        
        if self.use_wrapper:
            # âœ… Use wrapper's train method - works with ANY framework!
            optimizer = self.optimizer_class(self.model.parameters(), **self.optimizer_kwargs)
            self.wrapper.train(
                self.model, 
                self.trainloader, 
                self.epochs_per_round,
                optimizer=optimizer,
                criterion=self.criterion
            )
            print("âœ… Training completed (via wrapper)!")
        else:
            # âŒ Direct PyTorch training (legacy)
            optimizer = self.optimizer_class(self.model.parameters(), **self.optimizer_kwargs)
            
            self.model.train()
            for epoch in range(self.epochs_per_round):
                running_loss = 0.0
                correct = 0
                total = 0
                
                for batch_idx, (data, target) in enumerate(self.trainloader):
                    data, target = data.to(self.device), target.to(self.device)
                    
                    optimizer.zero_grad()
                    output = self.model(data)
                    loss = self.criterion(output, target)
                    loss.backward()
                    optimizer.step()
                    
                    running_loss += loss.item()
                    
                    # Calculate accuracy
                    _, predicted = torch.max(output.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
                
                avg_loss = running_loss / len(self.trainloader)
                accuracy = 100 * correct / total
                print(f"  Epoch {epoch+1}/{self.epochs_per_round} - "
                      f"Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
            
            print("âœ… Training completed!")
        
        print("="*70)
        
        return self.get_parameters(config={}), len(self.trainloader.dataset), {
            "round": self.current_round,
            "mode": "merge_trained" if self.is_merge_mode else "standard"
        }
    
    def evaluate(self, parameters, config):
        """Evaluate the model (framework-agnostic!)"""
        self.set_parameters(parameters)
        
        if self.use_wrapper:
            # âœ… Use wrapper's evaluate method - works with ANY framework!
            accuracy = self.wrapper.evaluate(self.model, self.testloader)
            print(f"\nðŸ“Š Evaluation (via wrapper) - Accuracy: {accuracy:.4f}")
            return 0.0, len(self.testloader.dataset), {"accuracy": accuracy}
        else:
            # âŒ Direct PyTorch evaluation (legacy)
            self.model.eval()
            test_loss = 0
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in self.testloader:
                    data, target = data.to(self.device), target.to(self.device)
                    output = self.model(data)
                    loss = self.criterion(output, target)
                    
                    test_loss += loss.item()
                    _, predicted = torch.max(output.data, 1)
                    total += target.size(0)
                    correct += (predicted == target).sum().item()
            
            accuracy = correct / total
            avg_loss = test_loss / len(self.testloader)
            
            print(f"\nðŸ“Š Evaluation - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
            
            return avg_loss, len(self.testloader.dataset), {"accuracy": accuracy}


def load_client_config(config_path):
    """Load client configuration from Python file"""
    import sys
    from pathlib import Path
    
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    sys.path.insert(0, str(config_path.parent))
    module_name = config_path.stem
    config = importlib.import_module(module_name)
    
    return config


def main():
    parser = argparse.ArgumentParser(description="Generic FL Client with Model Merging Support")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to client config file")
    parser.add_argument("--server-address", type=str, default="127.0.0.1:8080",
                       help="FL server address (default: 127.0.0.1:8080)")
    parser.add_argument("--client-id", type=int, default=0,
                       help="Client ID for data partitioning (default: 0)")
    parser.add_argument("--initial-model", type=str, default=None,
                       help="ðŸ†• Path to pre-trained model for merging (.pth, .h5, .pkl)")
    args = parser.parse_args()
    
    print("=" * 70)
    print("ðŸš€ GENERIC FEDERATED LEARNING CLIENT")
    print("=" * 70)
    
    # Load configuration
    print(f"\nðŸ“‹ Loading config from: {args.config}")
    config = load_client_config(args.config)
    
    # Get model class and kwargs
    model_class = config.MODEL_CLASS
    model_kwargs = config.MODEL_KWARGS
    
    # Get data loaders
    print(f"ðŸ“Š Loading data for client {args.client_id}...")
    train_loader, test_loader = config.get_data_loaders(args.client_id)
    
    # Get training configuration
    optimizer_class = getattr(config, 'OPTIMIZER_CLASS', optim.SGD)
    optimizer_kwargs = getattr(config, 'OPTIMIZER_KWARGS', {'lr': 0.01})
    criterion = getattr(config, 'CRITERION', nn.CrossEntropyLoss())
    epochs_per_round = getattr(config, 'EPOCHS_PER_ROUND', 3)
    
    # ðŸ†• Get wrapper configuration (NEW!)
    wrapper_class = getattr(config, 'WRAPPER_CLASS', None)
    wrapper_kwargs = getattr(config, 'WRAPPER_KWARGS', {})
    
    wrapper = None
    if wrapper_class:
        wrapper = wrapper_class(**wrapper_kwargs)
        print(f"âœ… Wrapper: {wrapper_class.__name__}")
    else:
        print(f"âš ï¸  No wrapper specified - using direct PyTorch")
    
    print(f"âœ… Model: {model_class.__name__}")
    print(f"âœ… Optimizer: {optimizer_class.__name__}")
    print(f"ðŸ“¡ Connecting to: {args.server_address}")
    
    # ðŸ†• Show model merging info if applicable
    if args.initial_model:
        print(f"\nðŸ”„ MODEL MERGING MODE")
        print(f"ðŸ“‚ Pre-trained model: {args.initial_model}")
        print(f"ðŸ“‹ Workflow:")
        print(f"   Round 1: Send existing model weights (no training)")
        print(f"   Round 2+: Train on local data and send updates")
    
    print("=" * 70)
    
    # Create client
    client = GenericClient(
        model_class=model_class,
        model_kwargs=model_kwargs,
        train_loader=train_loader,
        test_loader=test_loader,
        wrapper=wrapper,  # ðŸ†• Pass wrapper to client!
        optimizer_class=optimizer_class,
        optimizer_kwargs=optimizer_kwargs,
        criterion=criterion,
        epochs_per_round=epochs_per_round,
        initial_model_path=args.initial_model  # ðŸ†• NEW: Pass initial model path!
    )
    
    # Connect to server
    fl.client.start_numpy_client(
        server_address=args.server_address,
        client=client
    )
    
    print("\nðŸŽ‰ Client finished!")


if __name__ == "__main__":
    main()


