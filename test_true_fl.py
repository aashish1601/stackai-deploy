"""
Test TRUE Federated Learning

This script demonstrates the full TRUE FL workflow:
1. Creates test models and datasets
2. Starts the FL server
3. Runs two clients that train LOCALLY
4. Shows that data never leaves clients!

Run:
    python test_true_fl.py
"""

import os
import time
import subprocess
import requests
import threading
import numpy as np
import torch
from pathlib import Path

from model import Net


def create_test_data():
    """Create test models and datasets"""
    print("\n[1] Creating test data...")
    
    # Create two slightly different models
    model_a = Net(input_size=10, hidden_size=64, num_classes=3)
    model_b = Net(input_size=10, hidden_size=64, num_classes=3)
    
    torch.save(model_a.state_dict(), "test_model_a.pth")
    torch.save(model_b.state_dict(), "test_model_b.pth")
    print("    Created: test_model_a.pth, test_model_b.pth")
    
    # Create two different datasets (simulating different clients' private data)
    np.random.seed(42)
    
    # Client A's data - biased towards class 0
    x_a = np.random.randn(200, 10).astype(np.float32)
    y_a = np.random.choice([0, 1, 2], size=200, p=[0.6, 0.2, 0.2]).astype(np.int64)
    
    # Client B's data - biased towards class 2
    x_b = np.random.randn(300, 10).astype(np.float32)
    y_b = np.random.choice([0, 1, 2], size=300, p=[0.2, 0.2, 0.6]).astype(np.int64)
    
    # Save as CSV
    import pandas as pd
    df_a = pd.DataFrame(x_a, columns=[f'f{i}' for i in range(10)])
    df_a['label'] = y_a
    df_a.to_csv("test_dataset_a.csv", index=False)
    
    df_b = pd.DataFrame(x_b, columns=[f'f{i}' for i in range(10)])
    df_b['label'] = y_b
    df_b.to_csv("test_dataset_b.csv", index=False)
    
    print("    Created: test_dataset_a.csv (200 samples), test_dataset_b.csv (300 samples)")
    print("    Note: These datasets are DIFFERENT - simulating private client data!")
    return True


def run_client(api_url, job_id, client_id, model_path, data_path, epochs=3):
    """Run a client in a separate thread"""
    print(f"\n[CLIENT {client_id}] Starting...")
    print(f"    Model: {model_path}")
    print(f"    Data: {data_path} (STAYS LOCAL!)")
    
    # Import here to avoid circular imports
    import subprocess
    result = subprocess.run([
        "python", "fl_client.py",
        "--api-url", api_url,
        "--job-id", job_id,
        "--client-id", client_id,
        "--model", model_path,
        "--data", data_path,
        "--epochs", str(epochs)
    ], capture_output=False)


def main():
    API_URL = "http://localhost:8000"
    
    print("="*70)
    print("TRUE FEDERATED LEARNING TEST")
    print("="*70)
    print("\nThis demonstrates REAL federated learning:")
    print("  - Data NEVER leaves clients")
    print("  - Only model weights are shared")
    print("  - Server only aggregates, never trains")
    print("="*70)
    
    # Step 1: Create test data
    create_test_data()
    
    # Step 2: Check if server is running
    print("\n[2] Checking if server is running...")
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2)
        if resp.status_code == 200:
            print("    Server is running!")
    except:
        print("    Server not running. Start it with:")
        print("    python api_true_fl.py")
        print("\n    Then run this script again.")
        return
    
    # Step 3: Create FL job
    print("\n[3] Creating FL job...")
    resp = requests.post(f"{API_URL}/fl/create-job", json={
        "num_rounds": 3,
        "min_clients": 2
    })
    
    if resp.status_code != 200:
        print(f"    Error: {resp.text}")
        return
    
    job_data = resp.json()
    job_id = job_data['job_id']
    print(f"    Job ID: {job_id}")
    print(f"    Rounds: 3, Min clients: 2")
    
    # Step 4: Run clients in parallel
    print("\n[4] Starting clients (they train LOCALLY!)...")
    print("    Watch how data stays on each client!\n")
    
    # Run both clients
    thread_a = threading.Thread(target=run_client, args=(
        API_URL, job_id, "clientA", "test_model_a.pth", "test_dataset_a.csv", 3
    ))
    thread_b = threading.Thread(target=run_client, args=(
        API_URL, job_id, "clientB", "test_model_b.pth", "test_dataset_b.csv", 3
    ))
    
    thread_a.start()
    time.sleep(1)  # Slight delay so logs are clearer
    thread_b.start()
    
    thread_a.join()
    thread_b.join()
    
    # Step 5: Show results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    resp = requests.get(f"{API_URL}/fl/status/{job_id}")
    status = resp.json()
    
    print(f"\nJob Status: {status.get('status')}")
    print(f"Rounds Completed: {status.get('current_round')}")
    print(f"\nLast 10 logs:")
    for log in status.get('logs', [])[-10:]:
        print(f"  {log}")
    
    if status.get('status') == 'completed':
        print("\n[SUCCESS] TRUE FL completed!")
        print("\nKey points:")
        print("  - Client A's data (200 samples) NEVER left Client A")
        print("  - Client B's data (300 samples) NEVER left Client B")
        print("  - Server only saw model weights, not raw data")
        print("  - Final model is weighted average (A: 40%, B: 60% due to sample counts)")
        
        # Download result
        resp = requests.get(f"{API_URL}/fl/result/{job_id}")
        if resp.status_code == 200:
            with open("final_merged_model.npz", "wb") as f:
                f.write(resp.content)
            print("\n  Final model saved: final_merged_model.npz")
    
    # Cleanup
    print("\n[Cleanup] Removing test files...")
    for f in ["test_model_a.pth", "test_model_b.pth", 
              "test_dataset_a.csv", "test_dataset_b.csv"]:
        if Path(f).exists():
            Path(f).unlink()
    print("    Done!")


if __name__ == "__main__":
    main()
