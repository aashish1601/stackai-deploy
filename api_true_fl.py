"""
TRUE Federated Learning API

In TRUE FL:
- Clients train locally on their OWN data (data NEVER leaves client)
- Clients send ONLY model weights to server
- Server aggregates weights and sends back merged model
- Privacy preserved: server never sees raw data!

Flow:
    Client A (local data)  ──► weights ──┐
                                         ├──► Server aggregates ──► merged weights
    Client B (local data)  ──► weights ──┘

Endpoints:
    POST /fl/create-job           - Create new FL job
    POST /fl/submit-weights       - Client submits trained weights
    GET  /fl/get-weights/{job_id} - Client gets current merged weights
    GET  /fl/status/{job_id}      - Check job status
    GET  /fl/result/{job_id}      - Download final merged model
"""

import os
import json
import uuid
import shutil
import threading
from pathlib import Path
from datetime import datetime
from enum import Enum
from typing import List, Dict, Optional

import numpy as np
import torch
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Load environment variables
load_dotenv()


# Config
STORAGE_DIR = Path("./fl_storage")
JOBS_DIR = STORAGE_DIR / "jobs"
STORAGE_DIR.mkdir(exist_ok=True)
JOBS_DIR.mkdir(exist_ok=True)

# S3 Config
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
AWS_BUCKET_NAME = os.getenv("AWS_BUCKET_NAME")
S3_ENABLED = all([AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_BUCKET_NAME])


def get_s3_client():
    """Get S3 client with credentials from .env"""
    return boto3.client(
        's3',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION
    )


def upload_to_s3(local_path: Path, job_id: str, filename: str) -> str:
    """Upload file to S3 under job_id folder"""
    if not S3_ENABLED:
        print(f"S3 not configured, skipping upload")
        return None
    
    try:
        s3 = get_s3_client()
        s3_key = f"{job_id}/{filename}"
        
        s3.upload_file(str(local_path), AWS_BUCKET_NAME, s3_key)
        
        s3_url = f"s3://{AWS_BUCKET_NAME}/{s3_key}"
        print(f"Uploaded to S3: {s3_url}")
        return s3_url
    except ClientError as e:
        print(f"S3 upload failed: {e}")
        return None


app = FastAPI(title="TRUE Federated Learning API", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobStatus(str, Enum):
    WAITING = "waiting"         # Waiting for clients
    AGGREGATING = "aggregating" # Round in progress
    READY = "ready"             # Merged weights ready for next round
    COMPLETED = "completed"     # All rounds done
    FAILED = "failed"


class TrueFLJob:
    """
    True FL Job - Server only aggregates, never trains!
    """
    def __init__(self, job_id: str, num_rounds=3, min_clients=2):
        self.job_id = job_id
        self.num_rounds = num_rounds
        self.min_clients = min_clients
        self.current_round = 1
        self.status = JobStatus.WAITING
        
        # Track client submissions per round
        self.round_submissions: Dict[int, Dict[str, dict]] = {1: {}}
        
        # Merged weights (numpy arrays as bytes for storage)
        self.merged_weights_path: Optional[Path] = None
        self.weight_keys: List[str] = []
        self.s3_url: Optional[str] = None  # S3 URL after upload
        
        self.logs: List[str] = []
        self.created_at = datetime.now().isoformat()
        self.completed_at = None
        
        self.job_dir = JOBS_DIR / job_id
        self._setup_dirs()
    
    def _setup_dirs(self):
        self.job_dir.mkdir(exist_ok=True)
        (self.job_dir / "rounds").mkdir(exist_ok=True)
        (self.job_dir / "submissions").mkdir(exist_ok=True)
    
    def log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {msg}")
        print(f"[{self.job_id[:8]}] {msg}")
    
    def clients_in_round(self) -> int:
        return len(self.round_submissions.get(self.current_round, {}))
    
    def to_dict(self):
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "num_rounds": self.num_rounds,
            "current_round": self.current_round,
            "min_clients": self.min_clients,
            "clients_submitted": self.clients_in_round(),
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "logs": self.logs[-20:],
            "weights_ready": self.merged_weights_path is not None,
            "s3_url": self.s3_url
        }
    
    def save(self):
        state = {
            "job_id": self.job_id,
            "status": self.status.value,
            "num_rounds": self.num_rounds,
            "current_round": self.current_round,
            "min_clients": self.min_clients,
            "weight_keys": self.weight_keys,
            "logs": self.logs,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "merged_weights_path": str(self.merged_weights_path) if self.merged_weights_path else None,
            "s3_url": self.s3_url
        }
        with open(self.job_dir / "state.json", "w") as f:
            json.dump(state, f, indent=2)


jobs: Dict[str, TrueFLJob] = {}


# ==================== UTILITIES ====================

def load_weights_from_file(path: Path) -> tuple:
    """Load weights from .pth or .npz file"""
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
            # Use natural order for PyTorch-style keys (fc1.weight, fc1.bias, fc2.weight, ...)
            keys = [k for k in data.files if k != '_keys_order']
            if any('.' in k for k in keys):
                # Sort by layer number then by weight/bias
                def sort_key(k):
                    if '.' in k:
                        parts = k.replace('.', '_').split('_')
                        layer = parts[0]
                        param = parts[1] if len(parts) > 1 else ''
                        # weight before bias
                        return (layer, 0 if param == 'weight' else 1)
                    return (k, 0)
                keys = sorted(keys, key=sort_key)
            else:
                keys = sorted(keys)
        return [data[k] for k in keys], keys
    raise ValueError(f"Unsupported format: {ext}")


def fedavg(weights_list: List[List[np.ndarray]], samples: List[int] = None) -> List[np.ndarray]:
    """Federated Averaging - weighted by sample counts"""
    n = len(weights_list)
    if n == 0:
        raise ValueError("No weights to aggregate")
    if n == 1:
        return weights_list[0]
    
    # Weight by sample count (or equal weights if not provided)
    if samples:
        total = sum(samples)
        fracs = [s / total for s in samples]
    else:
        fracs = [1.0 / n] * n
    
    merged = []
    num_layers = len(weights_list[0])
    for layer_idx in range(num_layers):
        layer = np.zeros_like(weights_list[0][layer_idx], dtype=np.float64)
        for i, w in enumerate(weights_list):
            layer += fracs[i] * w[layer_idx].astype(np.float64)
        merged.append(layer.astype(np.float32))
    return merged


def aggregate_round(job: TrueFLJob):
    """Aggregate weights from all clients in current round"""
    job.status = JobStatus.AGGREGATING
    job.log(f"Round {job.current_round}: Aggregating {job.clients_in_round()} client submissions")
    job.save()
    
    try:
        submissions = job.round_submissions[job.current_round]
        
        # Load all submitted weights
        all_weights = []
        all_samples = []
        
        for client_id, info in submissions.items():
            w, keys = load_weights_from_file(Path(info['path']))
            all_weights.append(w)
            all_samples.append(info.get('num_samples', 1000))
            
            if not job.weight_keys:
                job.weight_keys = keys
        
        # FedAvg aggregation
        merged = fedavg(all_weights, all_samples)
        
        # Save merged weights for this round (include key order!)
        round_path = job.job_dir / "rounds" / f"round_{job.current_round}.npz"
        save_dict = {k: w for k, w in zip(job.weight_keys, merged)}
        save_dict['_keys_order'] = np.array(job.weight_keys, dtype=object)
        np.savez(str(round_path), **save_dict)
        job.merged_weights_path = round_path
        job.log(f"Round {job.current_round}: Aggregation complete -> {round_path.name}")
        
        # Check if this is the final round
        if job.current_round >= job.num_rounds:
            # Final round - save final model with key order
            final_path = job.job_dir / "merged_final.npz"
            final_dict = {k: w for k, w in zip(job.weight_keys, merged)}
            final_dict['_keys_order'] = np.array(job.weight_keys, dtype=object)
            np.savez(str(final_path), **final_dict)
            job.merged_weights_path = final_path
            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.now().isoformat()
            job.log(f"FL COMPLETE! Final model: {final_path}")
            
            # Upload to S3
            if S3_ENABLED:
                job.log("Uploading final model to S3...")
                s3_url = upload_to_s3(final_path, job.job_id, "merged_final.npz")
                if s3_url:
                    job.s3_url = s3_url
                    job.log(f"S3 upload complete: {s3_url}")
        else:
            # Move to next round
            job.current_round += 1
            job.round_submissions[job.current_round] = {}
            job.status = JobStatus.READY  # Ready for clients to download & train
            job.log(f"Ready for Round {job.current_round}")
        
        job.save()
        
    except Exception as e:
        job.status = JobStatus.FAILED
        job.log(f"ERROR: {e}")
        job.save()
        raise


# ==================== ENDPOINTS ====================

@app.get("/")
async def root():
    return {
        "message": "TRUE Federated Learning API",
        "mode": "Privacy-Preserving (Data stays on client!)",
        "docs": "/docs"
    }


@app.get("/health")
async def health():
    return {"status": "ok", "time": datetime.now().isoformat()}


class CreateJobRequest(BaseModel):
    num_rounds: int = 3
    min_clients: int = 2


@app.post("/fl/create-job")
async def create_job(req: CreateJobRequest):
    """
    Create a new FL job.
    
    Args:
        num_rounds: Number of FL rounds
        min_clients: Minimum clients required per round
    """
    job_id = str(uuid.uuid4())
    job = TrueFLJob(job_id, req.num_rounds, req.min_clients)
    job.log(f"Job created: {req.num_rounds} rounds, {req.min_clients} min clients")
    job.save()
    jobs[job_id] = job
    
    return {
        "job_id": job_id,
        "status": job.status.value,
        "message": f"Waiting for {req.min_clients} clients to submit weights for Round 1"
    }


@app.post("/fl/submit-weights")
async def submit_weights(
    bg: BackgroundTasks,
    job_id: str = Form(...),
    client_id: str = Form(...),
    weights_file: UploadFile = File(...),
    num_samples: int = Form(1000)
):
    """
    Client submits trained weights.
    
    This is called AFTER the client trains locally on their own data.
    The server NEVER sees the training data - only the weights!
    
    Args:
        job_id: The FL job ID
        client_id: Unique client identifier
        weights_file: Model weights (.pth or .npz)
        num_samples: Number of samples client trained on (for weighted averaging)
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    
    if job.status == JobStatus.COMPLETED:
        raise HTTPException(400, "Job already completed")
    if job.status == JobStatus.FAILED:
        raise HTTPException(400, "Job failed")
    if job.status == JobStatus.AGGREGATING:
        raise HTTPException(400, "Aggregation in progress, wait for next round")
    
    # Save client weights
    client_dir = job.job_dir / "submissions" / f"round_{job.current_round}"
    client_dir.mkdir(parents=True, exist_ok=True)
    
    weight_path = client_dir / f"{client_id}{Path(weights_file.filename).suffix}"
    with open(weight_path, "wb") as f:
        f.write(await weights_file.read())
    
    # Record submission
    job.round_submissions[job.current_round][client_id] = {
        "path": str(weight_path),
        "num_samples": num_samples,
        "submitted_at": datetime.now().isoformat()
    }
    job.log(f"Client '{client_id}' submitted weights ({num_samples} samples)")
    job.save()
    
    # Check if enough clients for this round
    if job.clients_in_round() >= job.min_clients:
        job.log(f"Min clients reached ({job.min_clients}), starting aggregation...")
        bg.add_task(aggregate_round, job)
    
    return {
        "job_id": job_id,
        "client_id": client_id,
        "round": job.current_round,
        "clients_submitted": job.clients_in_round(),
        "min_required": job.min_clients,
        "status": job.status.value,
        "message": "Weights submitted. Aggregation will start when min_clients reached."
    }


@app.get("/fl/get-weights/{job_id}")
async def get_weights(job_id: str):
    """
    Get current merged weights for next round of training.
    
    Clients call this to get the latest aggregated model before training locally.
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    
    if job.status == JobStatus.WAITING and job.current_round == 1:
        raise HTTPException(400, "No weights yet - waiting for first round submissions")
    
    if job.merged_weights_path is None or not Path(job.merged_weights_path).exists():
        raise HTTPException(404, "No merged weights available yet")
    
    return FileResponse(
        str(job.merged_weights_path),
        filename=f"merged_round_{job.current_round - 1 if job.status == JobStatus.READY else job.current_round}.npz"
    )


@app.get("/fl/status/{job_id}")
async def get_status(job_id: str):
    """Get detailed job status"""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    return jobs[job_id].to_dict()


@app.get("/fl/result/{job_id}")
async def get_result(job_id: str):
    """Download final merged model"""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    if job.status != JobStatus.COMPLETED:
        raise HTTPException(400, f"Job is {job.status.value}, not completed")
    
    final_path = job.job_dir / "merged_final.npz"
    if not final_path.exists():
        raise HTTPException(404, "Final model not found")
    
    return FileResponse(str(final_path), filename=f"merged_final_{job_id[:8]}.npz")


@app.get("/fl/jobs")
async def list_jobs():
    """List all FL jobs"""
    return {"jobs": [j.to_dict() for j in jobs.values()]}


@app.delete("/fl/job/{job_id}")
async def delete_job(job_id: str):
    """Delete an FL job"""
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    if job.status == JobStatus.AGGREGATING:
        raise HTTPException(400, "Cannot delete - aggregation in progress")
    
    if job.job_dir.exists():
        shutil.rmtree(job.job_dir)
    del jobs[job_id]
    return {"deleted": job_id}


# ==================== CLIENT HELPER ENDPOINTS ====================

@app.post("/fl/initialize-client")
async def initialize_client(
    job_id: str = Form(...),
    client_id: str = Form(...),
    model_file: UploadFile = File(...)
):
    """
    Optional: Client registers with initial model for Round 1.
    
    For Round 1, clients can either:
    1. Use this endpoint to register their initial model
    2. Or call /fl/submit-weights directly with their trained weights
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    
    job = jobs[job_id]
    
    if job.current_round != 1:
        raise HTTPException(400, "Initialize only works for Round 1")
    
    # Save and redirect to submit
    client_dir = job.job_dir / "submissions" / f"round_{job.current_round}"
    client_dir.mkdir(parents=True, exist_ok=True)
    
    weight_path = client_dir / f"{client_id}{Path(model_file.filename).suffix}"
    with open(weight_path, "wb") as f:
        f.write(await model_file.read())
    
    job.round_submissions[job.current_round][client_id] = {
        "path": str(weight_path),
        "num_samples": 0,  # Initial model, no training yet
        "submitted_at": datetime.now().isoformat()
    }
    job.log(f"Client '{client_id}' initialized with model")
    job.save()
    
    return {
        "job_id": job_id,
        "client_id": client_id,
        "message": "Initialized. After aggregation, call GET /fl/get-weights to get merged model, train locally, then submit updated weights."
    }


if __name__ == "__main__":
    import uvicorn
    
    # Get port from environment (Railway sets this)
    port = int(os.getenv("PORT", 8000))
    
    print("\n" + "="*60)
    print("TRUE FEDERATED LEARNING API")
    print("="*60)
    print("\nPRIVACY-PRESERVING: Data NEVER leaves clients!")
    print("\nWorkflow:")
    print("  1. Server creates job")
    print("  2. Clients train locally on their own data")
    print("  3. Clients submit ONLY weights (not data!)")
    print("  4. Server aggregates weights")
    print("  5. Clients download merged weights, train again")
    print("  6. Repeat for N rounds")
    print("\nEndpoints:")
    print("  POST /fl/create-job       - Create FL job")
    print("  POST /fl/submit-weights   - Client submits trained weights")
    print("  GET  /fl/get-weights/{id} - Get merged weights for next round")
    print("  GET  /fl/status/{id}      - Check progress")
    print("  GET  /fl/result/{id}      - Download final model")
    print(f"\nDocs: http://localhost:{port}/docs")
    print("="*60 + "\n")
    
    # For local dev use reload, for production (Railway) don't
    is_production = os.getenv("RAILWAY_ENVIRONMENT") is not None
    uvicorn.run("api_true_fl:app", host="0.0.0.0", port=port, reload=not is_production)
