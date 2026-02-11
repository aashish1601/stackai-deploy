"""
TRUE Federated Learning Client

This client:
1. Trains locally on its OWN data (data stays private!)
2. Sends ONLY weights to server
3. Downloads merged weights
4. Repeats for N rounds

Usage:
    python fl_client.py --job-id <JOB_ID> --client-id clientA --model model_a.pth --data dataset_a.csv

The server NEVER sees your data!
"""

import argparse
import time
import requests
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

from model import Net
from framework_adapters import PyTorchAdapter


def load_dataset(path: str):
    """Load dataset from various formats"""
    path = Path(path)
    ext = path.suffix.lower()
    
    if ext == '.csv':
        import pandas as pd
        df = pd.read_csv(path)
        # Auto-detect label column
        label_cols = ['label', 'labels', 'target', 'y', 'Y', 'class']
        y_col = next((c for c in label_cols if c in df.columns), df.columns[-1])
        x_cols = [c for c in df.columns if c != y_col]
        return df[x_cols].values.astype(np.float32), df[y_col].values.astype(np.int64)
    
    elif ext == '.npz':
        data = np.load(path)
        x_keys = ['data', 'x', 'X', 'features']
        y_keys = ['labels', 'y', 'Y', 'target']
        x_key = next((k for k in x_keys if k in data.files), data.files[0])
        y_key = next((k for k in y_keys if k in data.files), data.files[1] if len(data.files) > 1 else None)
        x = data[x_key].astype(np.float32)
        y = data[y_key].astype(np.int64) if y_key else np.zeros(len(x), dtype=np.int64)
        return x, y
    
    elif ext == '.npy':
        arr = np.load(path)
        return arr[:, :-1].astype(np.float32), arr[:, -1].astype(np.int64)
    
    raise ValueError(f"Unsupported format: {ext}")


def load_model_weights(path: str):
    """Load model weights from file"""
    path = Path(path)
    ext = path.suffix.lower()
    
    if ext in ['.pth', '.pt']:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        return [v.cpu().numpy() for v in state.values()], list(state.keys())
    
    elif ext == '.npz':
        data = np.load(path, allow_pickle=True)
        # Check if key order was saved
        if '_keys_order' in data.files:
            keys = list(data['_keys_order'])
        else:
            # Use natural order for PyTorch-style keys
            keys = [k for k in data.files if k != '_keys_order']
            if any('.' in k for k in keys):
                def sort_key(k):
                    if '.' in k:
                        parts = k.replace('.', '_').split('_')
                        layer = parts[0]
                        param = parts[1] if len(parts) > 1 else ''
                        return (layer, 0 if param == 'weight' else 1)
                    return (k, 0)
                keys = sorted(keys, key=sort_key)
            else:
                keys = sorted(keys)
        return [data[k] for k in keys], keys
    
    raise ValueError(f"Unsupported format: {ext}")


def save_weights_npz(weights, keys, path):
    """Save weights as NPZ file"""
    np.savez(path, **{k: w for k, w in zip(keys, weights)})


def train_local(model, adapter, x, y, epochs=5, lr=0.01):
    """Train model locally on client's own data"""
    device = adapter.device
    
    X = torch.tensor(x, dtype=torch.float32)
    Y = torch.tensor(y, dtype=torch.long)
    
    if X.ndim > 2:
        X = X.view(X.size(0), -1)
    
    loader = DataLoader(TensorDataset(X, Y), batch_size=32, shuffle=True)
    
    model.to(device)
    model.train()
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    
    for epoch in range(epochs):
        loss_sum, correct, total = 0.0, 0, 0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            _, pred = torch.max(out.data, 1)
            total += by.size(0)
            correct += (pred == by).sum().item()
        
        acc = 100 * correct / total
        avg_loss = loss_sum / len(loader)
        print(f"    Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Acc: {acc:.2f}%")
    
    return adapter.get_parameters(model)


def main():
    parser = argparse.ArgumentParser(description="TRUE FL Client - Train locally, share only weights")
    parser.add_argument("--api-url", default="http://localhost:8000", help="FL API URL")
    parser.add_argument("--job-id", required=True, help="FL job ID")
    parser.add_argument("--client-id", required=True, help="Unique client ID")
    parser.add_argument("--model", required=True, help="Path to initial model (.pth or .npz)")
    parser.add_argument("--data", required=True, help="Path to local dataset (stays private!)")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per round")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    args = parser.parse_args()
    
    print("="*60)
    print("TRUE FEDERATED LEARNING CLIENT")
    print("="*60)
    print(f"API: {args.api_url}")
    print(f"Job: {args.job_id}")
    print(f"Client: {args.client_id}")
    print(f"Model: {args.model}")
    print(f"Data: {args.data} (STAYS LOCAL - never sent to server!)")
    print("="*60)
    
    # Load local data (this NEVER leaves the client!)
    print("\n[1/5] Loading local dataset...")
    x, y = load_dataset(args.data)
    print(f"      Loaded {len(x)} samples, {x.shape[1]} features")
    
    # Load initial model
    print("\n[2/5] Loading initial model...")
    weights, keys = load_model_weights(args.model)
    print(f"      Loaded {len(weights)} layers")
    
    # Infer model architecture from weights
    input_size = weights[0].shape[1]  # fc1.weight: [hidden, input]
    hidden_size = weights[0].shape[0]
    num_classes = weights[-2].shape[0]  # fc3.weight: [classes, hidden]
    
    print(f"      Architecture: {input_size} -> {hidden_size} -> {num_classes}")
    
    # Create adapter
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    adapter = PyTorchAdapter(device=device)
    print(f"      Device: {device}")
    
    # FL loop
    current_round = 1
    max_rounds = 10  # Safety limit
    
    while current_round <= max_rounds:
        print(f"\n{'='*60}")
        print(f"ROUND {current_round}")
        print("="*60)
        
        # Check job status
        print("\n[3/5] Checking job status...")
        try:
            resp = requests.get(f"{args.api_url}/fl/status/{args.job_id}")
            if resp.status_code == 404:
                print("      Job not found!")
                return
            status = resp.json()
        except Exception as e:
            print(f"      Error: {e}")
            time.sleep(5)
            continue
        
        server_round = status.get('current_round', 1)
        job_status = status.get('status', 'unknown')
        
        print(f"      Job status: {job_status}")
        print(f"      Server round: {server_round}")
        
        if job_status == 'completed':
            print("\n[DONE] FL completed! Downloading final model...")
            resp = requests.get(f"{args.api_url}/fl/result/{args.job_id}")
            if resp.status_code == 200:
                final_path = Path(f"final_model_{args.client_id}.npz")
                with open(final_path, 'wb') as f:
                    f.write(resp.content)
                print(f"       Saved: {final_path}")
            return
        
        if job_status == 'failed':
            print("\n[ERROR] Job failed!")
            return
        
        # If server is ahead, get merged weights first
        if current_round > 1 or (job_status == 'ready' and status.get('weights_ready')):
            print("\n[3.5] Downloading merged weights from previous round...")
            try:
                resp = requests.get(f"{args.api_url}/fl/get-weights/{args.job_id}")
                if resp.status_code == 200:
                    merged_path = Path(f"temp_merged_{args.client_id}.npz")
                    with open(merged_path, 'wb') as f:
                        f.write(resp.content)
                    weights, keys = load_model_weights(str(merged_path))
                    print(f"        Loaded merged weights from server")
                    merged_path.unlink()  # Clean up temp file
                elif resp.status_code == 400:
                    print(f"        No merged weights yet (first round)")
            except Exception as e:
                print(f"        Could not get merged weights: {e}")
        
        # Create model with current weights
        print("\n[4/5] Training locally (DATA STAYS HERE!)...")
        model = Net(input_size=input_size, hidden_size=hidden_size, num_classes=num_classes)
        adapter.set_parameters(model, weights)
        
        # Train locally
        updated_weights = train_local(model, adapter, x, y, args.epochs, args.lr)
        
        # Save weights to file for upload
        print("\n[5/5] Submitting weights to server...")
        temp_weights = Path(f"temp_weights_{args.client_id}.npz")
        save_weights_npz(updated_weights, keys, str(temp_weights))
        
        # Submit weights (NOT data!)
        with open(temp_weights, 'rb') as f:
            files = {'weights_file': (temp_weights.name, f, 'application/octet-stream')}
            data = {
                'job_id': args.job_id,
                'client_id': args.client_id,
                'num_samples': len(x)
            }
            resp = requests.post(f"{args.api_url}/fl/submit-weights", files=files, data=data)
        
        temp_weights.unlink()  # Clean up
        
        if resp.status_code == 200:
            result = resp.json()
            print(f"      Submitted! Clients in round: {result.get('clients_submitted')}/{result.get('min_required')}")
        else:
            print(f"      Error: {resp.text}")
            time.sleep(5)
            continue
        
        # Wait for aggregation
        print("\n[*] Waiting for aggregation...")
        while True:
            time.sleep(3)
            resp = requests.get(f"{args.api_url}/fl/status/{args.job_id}")
            status = resp.json()
            job_status = status.get('status')
            
            if job_status == 'completed':
                break
            elif job_status == 'ready':
                print(f"      Round {status.get('current_round') - 1} aggregated!")
                break
            elif job_status == 'failed':
                print("      Job failed!")
                return
            elif job_status == 'aggregating':
                print("      Aggregating...", end='\r')
            else:
                print(f"      Status: {job_status}")
        
        current_round += 1
    
    print("\nMax rounds reached.")


if __name__ == "__main__":
    main()
