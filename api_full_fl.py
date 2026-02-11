import os
import json
import uuid
import shutil
import zipfile
import asyncio
import threading
import requests
from pathlib import Path
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from framework_adapters import PyTorchAdapter
from model import Net


# Config
STORAGE_DIR = Path("./fl_storage")
JOBS_DIR = STORAGE_DIR / "jobs"
STORAGE_DIR.mkdir(exist_ok=True)
JOBS_DIR.mkdir(exist_ok=True)


# App
app = FastAPI(title="Federated Learning API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobStatus(str, Enum):
    CREATED = "created"
    WAITING = "waiting"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class FLJob:
    def __init__(self, job_id: str, num_rounds=3, epochs=3, min_clients=2, lr=0.01):
        self.job_id = job_id
        self.num_rounds = num_rounds
        self.epochs = epochs
        self.min_clients = min_clients
        self.lr = lr
        self.status = JobStatus.CREATED
        self.clients: Dict[str, Dict] = {}
        self.current_round = 0
        self.logs: List[str] = []
        self.created_at = datetime.now().isoformat()
        self.started_at = None
        self.completed_at = None
        self.error = None
        self.result_path = None
        self.job_dir = JOBS_DIR / job_id
        self._setup_dirs()

    def _setup_dirs(self):
        self.job_dir.mkdir(exist_ok=True)
        (self.job_dir / "clients").mkdir(exist_ok=True)
        (self.job_dir / "rounds").mkdir(exist_ok=True)

    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {msg}")
        print(f"[{self.job_id[:8]}] {msg}")

    def to_dict(self):
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "num_rounds": self.num_rounds,
            "epochs": self.epochs,
            "min_clients": self.min_clients,
            "lr": self.lr,
            "current_round": self.current_round,
            "num_clients": len(self.clients),
            "clients": list(self.clients.keys()),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "logs": self.logs[-20:],
            "error": self.error,
            "result_available": self.result_path is not None
        }

    def save(self):
        state = {
            "job_id": self.job_id,
            "status": self.status.value,
            "num_rounds": self.num_rounds,
            "epochs": self.epochs,
            "min_clients": self.min_clients,
            "lr": self.lr,
            "current_round": self.current_round,
            "clients": self.clients,
            "logs": self.logs,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "error": self.error,
            "result_path": str(self.result_path) if self.result_path else None
        }
        with open(self.job_dir / "state.json", "w") as f:
            json.dump(state, f, indent=2)


jobs: Dict[str, FLJob] = {}


# ==================== UTILITIES ====================

def download_file(url: str, save_path: Path, timeout=300) -> Path:
    try:
        response = requests.get(url, stream=True, timeout=timeout)
        response.raise_for_status()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        return save_path
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Download failed: {url} - {e}")


def filename_from_url(url: str) -> str:
    path = urlparse(url).path
    name = path.split('/')[-1] if '/' in path else 'file'
    return name.split('?')[0] if '?' in name else name


def load_weights(path: str) -> tuple:
    ext = Path(path).suffix.lower()
    if ext in ['.pth', '.pt']:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        return [v.cpu().numpy() for v in state.values()], list(state.keys())
    elif ext == '.npz':
        data = np.load(path)
        keys = sorted(data.files)
        return [data[k] for k in keys], keys
    raise ValueError(f"Unsupported: {ext}")


def fedavg(weights_list: List[List[np.ndarray]], samples: List[int] = None) -> List[np.ndarray]:
    n = len(weights_list)
    if n == 0:
        raise ValueError("No models")
    if n == 1:
        return weights_list[0]
    
    num_layers = len(weights_list[0])
    for i, w in enumerate(weights_list):
        if len(w) != num_layers:
            raise ValueError(f"Architecture mismatch at model {i}")
    
    if samples:
        total = sum(samples)
        fracs = [s / total for s in samples]
    else:
        fracs = [1.0 / n] * n
    
    merged = []
    for layer_idx in range(num_layers):
        layer = np.zeros_like(weights_list[0][layer_idx], dtype=np.float64)
        for i, w in enumerate(weights_list):
            layer += fracs[i] * w[layer_idx].astype(np.float64)
        merged.append(layer.astype(np.float32))
    return merged


def load_dataset(path: str, label_col: str = None) -> tuple:
    path = Path(path)
    ext = path.suffix.lower()
    
    if ext == '.csv':
        return _load_csv(path, label_col)
    elif ext in ['.xlsx', '.xls']:
        return _load_excel(path, label_col)
    elif ext == '.json':
        return _load_json(path, label_col)
    elif ext == '.npy':
        return _load_npy(path)
    elif ext == '.npz':
        return _load_npz(path)
    elif ext == '.parquet':
        return _load_parquet(path, label_col)
    elif ext == '.zip':
        return _load_zip(path)
    raise ValueError(f"Unsupported format: {ext}")


def _load_csv(path, label_col):
    import pandas as pd
    df = pd.read_csv(path)
    return _df_to_arrays(df, label_col)


def _load_excel(path, label_col):
    import pandas as pd
    df = pd.read_excel(path)
    return _df_to_arrays(df, label_col)


def _load_json(path, label_col):
    with open(path) as f:
        data = json.load(f)
    
    if isinstance(data, dict):
        x_key = next((k for k in ['data', 'x', 'X', 'features'] if k in data), None)
        y_key = next((k for k in ['labels', 'y', 'Y', 'target'] if k in data), None)
        if x_key and y_key:
            return np.array(data[x_key], dtype=np.float32), np.array(data[y_key], dtype=np.int64), None, None
    
    if isinstance(data, list):
        import pandas as pd
        df = pd.DataFrame(data)
        return _df_to_arrays(df, label_col)
    
    raise ValueError("Invalid JSON structure")


def _load_npy(path):
    arr = np.load(path)
    if arr.ndim == 2:
        return arr[:, :-1].astype(np.float32), arr[:, -1].astype(np.int64), None, None
    return arr.astype(np.float32), np.zeros(len(arr), dtype=np.int64), None, None


def _load_npz(path):
    data = np.load(path)
    x_key = next((k for k in ['data', 'x', 'X', 'features'] if k in data.files), None)
    y_key = next((k for k in ['labels', 'y', 'Y', 'target'] if k in data.files), None)
    
    x = data[x_key].astype(np.float32) if x_key else None
    y = data[y_key].astype(np.int64) if y_key else None
    
    if x is None:
        raise ValueError("No data found in npz")
    if y is None:
        y = np.zeros(len(x), dtype=np.int64)
    
    return x, y, None, None


def _load_parquet(path, label_col):
    import pandas as pd
    df = pd.read_parquet(path)
    return _df_to_arrays(df, label_col)


def _load_zip(path):
    extract_dir = path.parent / "extracted"
    with zipfile.ZipFile(path, 'r') as zf:
        zf.extractall(extract_dir)
    
    for pattern in ['*.csv', '*.xlsx', '*.json', '*.npy', '*.npz']:
        files = list(extract_dir.rglob(pattern))
        if files:
            return load_dataset(str(files[0]))
    
    from torchvision import datasets, transforms
    train_dir = next(extract_dir.rglob("train"), None)
    if train_dir is None:
        subdirs = [d for d in extract_dir.iterdir() if d.is_dir() and not d.name.startswith('__')]
        if subdirs:
            train_dir = extract_dir
    
    if train_dir:
        transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.Grayscale(),
            transforms.ToTensor(),
        ])
        ds = datasets.ImageFolder(str(train_dir), transform=transform)
        data = np.array([img.numpy().flatten() for img, _ in ds], dtype=np.float32)
        labels = np.array([lbl for _, lbl in ds], dtype=np.int64)
        return data, labels, None, None
    
    raise ValueError("No valid data in ZIP")


def _df_to_arrays(df, label_col):
    if label_col and label_col in df.columns:
        y_col = label_col
    else:
        candidates = ['label', 'labels', 'target', 'y', 'Y', 'class']
        y_col = next((c for c in candidates if c in df.columns), df.columns[-1])
    
    x_cols = [c for c in df.columns if c != y_col]
    return df[x_cols].values.astype(np.float32), df[y_col].values.astype(np.int64), None, None


def train_model(weights, keys, x, y, epochs, lr, log_fn=print):
    if x.ndim == 4:
        X = torch.tensor(x, dtype=torch.float32)
    elif x.ndim == 3:
        X = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
    else:
        X = torch.tensor(x, dtype=torch.float32)
    
    Y = torch.tensor(y, dtype=torch.long)
    if X.ndim > 2:
        X = X.view(X.size(0), -1)
    
    loader = DataLoader(TensorDataset(X, Y), batch_size=32, shuffle=True)
    
    input_size = X.shape[1]
    hidden_size = weights[0].shape[0]
    num_classes = weights[-2].shape[0]
    
    model = Net(input_size=input_size, hidden_size=hidden_size, num_classes=num_classes)
    adapter = PyTorchAdapter(device='cuda' if torch.cuda.is_available() else 'cpu')
    adapter.set_parameters(model, weights)
    
    device = adapter.device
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
        log_fn(f"  Epoch {epoch+1}/{epochs} - Loss: {loss_sum/len(loader):.4f}, Acc: {100*correct/total:.2f}%")
    
    return adapter.get_parameters(model)


async def run_fl(job: FLJob):
    try:
        job.status = JobStatus.RUNNING
        job.started_at = datetime.now().isoformat()
        job.log("Starting FL")
        job.save()
        
        client_weights, client_keys, client_data = [], None, []
        
        for cid, info in job.clients.items():
            job.log(f"Loading {cid}")
            w, k = load_weights(info['model_path'])
            client_weights.append(w)
            if client_keys is None:
                client_keys = k
            
            if info.get('dataset_path'):
                x, y, _, _ = load_dataset(info['dataset_path'], info.get('label_column'))
                client_data.append({'id': cid, 'x': x, 'y': y, 'n': len(x)})
                job.log(f"  Dataset: {len(x)} samples")
        
        job.current_round = 1
        job.log(f"Round 1: Merging {len(client_weights)} models")
        merged = fedavg(client_weights)
        np.savez(str(job.job_dir / "rounds/round_1.npz"), **{k: w for k, w in zip(client_keys, merged)})
        job.save()
        
        for r in range(2, job.num_rounds + 1):
            job.current_round = r
            job.log(f"Round {r}: Training")
            
            trained, samples = [], []
            for c in client_data:
                job.log(f"  Training on {c['id']} ({c['n']} samples)")
                w = train_model(merged.copy(), client_keys, c['x'], c['y'], job.epochs, job.lr, job.log)
                trained.append(w)
                samples.append(c['n'])
            
            job.log(f"  Aggregating {len(trained)} updates")
            merged = fedavg(trained, samples)
            np.savez(str(job.job_dir / f"rounds/round_{r}.npz"), **{k: w for k, w in zip(client_keys, merged)})
            job.save()
        
        final_path = job.job_dir / "merged_final.npz"
        np.savez(str(final_path), **{k: w for k, w in zip(client_keys, merged)})
        
        job.result_path = final_path
        job.status = JobStatus.COMPLETED
        job.completed_at = datetime.now().isoformat()
        job.log(f"Done! Final: {final_path}")
        job.save()
        
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)
        job.log(f"ERROR: {e}")
        job.save()
        raise


def run_fl_sync(job_id: str):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(run_fl(jobs[job_id]))


# ==================== ENDPOINTS ====================

@app.get("/")
async def root():
    return {"message": "Federated Learning API", "docs": "/docs"}


@app.get("/health")
async def health():
    return {"status": "ok", "time": datetime.now().isoformat()}


class CreateJobRequest(BaseModel):
    num_rounds: int = 3
    epochs: int = 3
    min_clients: int = 2
    lr: float = 0.01


@app.post("/fl/create-job")
async def create_job(req: CreateJobRequest):
    job_id = str(uuid.uuid4())
    job = FLJob(job_id, req.num_rounds, req.epochs, req.min_clients, req.lr)
    job.status = JobStatus.WAITING
    job.log(f"Created: {req.num_rounds} rounds, {req.min_clients} clients")
    job.save()
    jobs[job_id] = job
    return {"job_id": job_id, "status": job.status.value}


@app.post("/fl/upload-client")
async def upload_client(
    job_id: str = Form(...),
    client_id: str = Form(...),
    model: UploadFile = File(...),
    dataset: UploadFile = File(...),
    label_column: str = Form(None)
):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    if job.status not in [JobStatus.CREATED, JobStatus.WAITING]:
        raise HTTPException(400, f"Job is {job.status.value}")
    
    client_dir = job.job_dir / "clients" / client_id
    client_dir.mkdir(exist_ok=True)
    
    model_path = client_dir / f"model{Path(model.filename).suffix}"
    dataset_path = client_dir / f"dataset{Path(dataset.filename).suffix}"
    
    with open(model_path, "wb") as f:
        f.write(await model.read())
    with open(dataset_path, "wb") as f:
        f.write(await dataset.read())
    
    job.clients[client_id] = {
        "model_path": str(model_path),
        "dataset_path": str(dataset_path),
        "label_column": label_column
    }
    job.log(f"Client '{client_id}' registered")
    
    if len(job.clients) >= job.min_clients:
        job.status = JobStatus.READY
        job.log("Job ready")
    
    job.save()
    return {
        "client_id": client_id,
        "job_id": job_id,
        "clients": len(job.clients),
        "status": job.status.value
    }


@app.post("/fl/start/{job_id}")
async def start_job(job_id: str, bg: BackgroundTasks):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    if job.status == JobStatus.RUNNING:
        raise HTTPException(400, "Already running")
    if job.status == JobStatus.COMPLETED:
        raise HTTPException(400, "Already completed")
    if len(job.clients) < job.min_clients:
        raise HTTPException(400, f"Need {job.min_clients} clients, have {len(job.clients)}")
    
    threading.Thread(target=run_fl_sync, args=(job_id,)).start()
    return {"job_id": job_id, "status": "started"}


@app.get("/fl/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id].to_dict()


@app.get("/fl/result/{job_id}")
async def get_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    if job.status != JobStatus.COMPLETED:
        raise HTTPException(400, f"Job is {job.status.value}")
    if not job.result_path or not Path(job.result_path).exists():
        raise HTTPException(404, "Result not found")
    
    return FileResponse(str(job.result_path), filename=f"merged_{job_id[:8]}.npz")


@app.get("/fl/jobs")
async def list_jobs():
    return {"jobs": [j.to_dict() for j in jobs.values()]}


@app.delete("/fl/job/{job_id}")
async def delete_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    if job.status == JobStatus.RUNNING:
        raise HTTPException(400, "Cannot delete running job")
    
    if job.job_dir.exists():
        shutil.rmtree(job.job_dir)
    del jobs[job_id]
    return {"deleted": job_id}


@app.post("/fl/run")
async def run_fl_auto(
    bg: BackgroundTasks,
    model_a: UploadFile = File(...),
    dataset_a: UploadFile = File(...),
    model_b: UploadFile = File(...),
    dataset_b: UploadFile = File(...),
    rounds: int = Form(3),
    epochs: int = Form(5),
    lr: float = Form(0.01)
):
    job_id = str(uuid.uuid4())
    job = FLJob(job_id, rounds, epochs, 2, lr)
    jobs[job_id] = job
    
    for name, model, dataset in [("A", model_a, dataset_a), ("B", model_b, dataset_b)]:
        client_dir = job.job_dir / "clients" / f"client{name}"
        client_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = client_dir / f"model{Path(model.filename).suffix}"
        dataset_path = client_dir / f"dataset{Path(dataset.filename).suffix}"
        
        with open(model_path, "wb") as f:
            f.write(await model.read())
        with open(dataset_path, "wb") as f:
            f.write(await dataset.read())
        
        job.clients[f"client{name}"] = {
            "model_path": str(model_path),
            "dataset_path": str(dataset_path)
        }
    
    job.status = JobStatus.RUNNING
    job.save()
    bg.add_task(run_fl_sync, job_id)
    
    return {
        "job_id": job_id,
        "status": f"/fl/status/{job_id}",
        "result": f"/fl/result/{job_id}"
    }


class S3Request(BaseModel):
    model_a_url: str
    dataset_a_url: str
    model_b_url: str
    dataset_b_url: str
    rounds: int = 3
    epochs: int = 5
    lr: float = 0.01


@app.post("/fl/run-s3")
async def run_fl_s3(bg: BackgroundTasks, req: S3Request):
    job_id = str(uuid.uuid4())
    job = FLJob(job_id, req.rounds, req.epochs, 2, req.lr)
    jobs[job_id] = job
    job.log("Downloading files...")
    
    try:
        for name, model_url, data_url in [
            ("A", req.model_a_url, req.dataset_a_url),
            ("B", req.model_b_url, req.dataset_b_url)
        ]:
            client_dir = job.job_dir / "clients" / f"client{name}"
            client_dir.mkdir(parents=True, exist_ok=True)
            
            model_ext = Path(filename_from_url(model_url)).suffix or '.pth'
            data_ext = Path(filename_from_url(data_url)).suffix or '.csv'
            
            model_path = client_dir / f"model{model_ext}"
            data_path = client_dir / f"dataset{data_ext}"
            
            job.log(f"Downloading client {name} model...")
            download_file(model_url, model_path)
            job.log(f"Downloading client {name} dataset...")
            download_file(data_url, data_path)
            
            job.clients[f"client{name}"] = {
                "model_path": str(model_path),
                "dataset_path": str(data_path)
            }
        
        job.log("Downloads complete. Starting FL...")
        job.status = JobStatus.RUNNING
        job.save()
        bg.add_task(run_fl_sync, job_id)
        
        return {
            "job_id": job_id,
            "status": f"/fl/status/{job_id}",
            "result": f"/fl/result/{job_id}"
        }
        
    except Exception as e:
        job.status = JobStatus.FAILED
        job.error = str(e)
        job.save()
        raise HTTPException(500, str(e))


@app.post("/merge")
async def quick_merge(model_a: UploadFile = File(...), model_b: UploadFile = File(...)):
    temp_a = STORAGE_DIR / f"temp_a_{model_a.filename}"
    temp_b = STORAGE_DIR / f"temp_b_{model_b.filename}"
    
    try:
        with open(temp_a, "wb") as f:
            f.write(await model_a.read())
        with open(temp_b, "wb") as f:
            f.write(await model_b.read())
        
        w_a, keys = load_weights(str(temp_a))
        w_b, _ = load_weights(str(temp_b))
        merged = fedavg([w_a, w_b])
        
        out = STORAGE_DIR / f"merged_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        np.savez(str(out), **{k: w for k, w in zip(keys, merged)})
        return FileResponse(str(out), filename=out.name)
    finally:
        for f in [temp_a, temp_b]:
            if f.exists():
                f.unlink()


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*50)
    print("FEDERATED LEARNING API")
    print("="*50)
    print("\nEndpoints:")
    print("  POST /fl/run      - Upload files & run FL")
    print("  POST /fl/run-s3   - Send URLs & run FL")
    print("  GET  /fl/status   - Check progress")
    print("  GET  /fl/result   - Download result")
    print("\nDocs: http://localhost:8000/docs")
    print("="*50 + "\n")
    uvicorn.run("api_full_fl:app", host="0.0.0.0", port=8000, reload=True)
