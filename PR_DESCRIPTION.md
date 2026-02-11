# Federated Learning API with S3 Integration

## Overview

Added a FastAPI-based REST API for running federated learning jobs with support for both:
1. **TRUE Federated Learning** - Data stays on clients, server only aggregates weights (privacy-preserving)
2. **Centralized FL Simulation** - Upload models + datasets for quick testing

## Features

### 1. TRUE Federated Learning API (`api_true_fl.py`)

**Privacy-Preserving**: Data NEVER leaves clients!

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/fl/create-job` | POST | Create FL job |
| `/fl/submit-weights` | POST | Client submits trained weights (NOT data!) |
| `/fl/get-weights/{job_id}` | GET | Get merged weights for next round |
| `/fl/status/{job_id}` | GET | Check job progress |
| `/fl/result/{job_id}` | GET | Download final merged model |

**Workflow:**
```
Client A (local data)  ──► train locally ──► weights ──┐
                                                        ├──► Server aggregates ──► merged weights
Client B (local data)  ──► train locally ──► weights ──┘
```

### 2. FL Client (`fl_client.py`)

Python client that:
- Trains locally on client's OWN private data
- Sends ONLY model weights to server
- Downloads merged weights between rounds
- Repeats for N FL rounds

```bash
python fl_client.py --job-id <JOB_ID> --client-id clientA \
    --model model_a.pth --data local_dataset.csv
```

### 3. Centralized FL API (`api_full_fl.py`)

Complete REST API for federated learning with the following endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/fl/run` | POST | Upload models + datasets directly, auto-starts FL |
| `/fl/run-s3` | POST | Send S3 URLs, downloads and runs FL |
| `/fl/status/{job_id}` | GET | Check job progress |
| `/fl/result/{job_id}` | GET | Download merged model |
| `/fl/jobs` | GET | List all jobs |
| `/fl/job/{job_id}` | DELETE | Delete a job |
| `/merge` | POST | Quick merge without training |

### 2. S3 Integration

- Downloads models and datasets from any S3-compatible storage
- Supports presigned URLs for private buckets
- Works with AWS S3, Google Cloud Storage, Azure Blob Storage
- Streaming downloads for large files

### 3. Multi-Format Dataset Support

Accepts datasets in multiple formats:
- CSV (.csv)
- Excel (.xlsx, .xls)
- JSON (.json)
- NumPy (.npy, .npz)
- Parquet (.parquet)
- ZIP archives with images or data files

### 4. Federated Learning Process

- FedAvg algorithm with weighted averaging
- Multi-round training (configurable rounds)
- Background job processing
- Real-time status tracking
- Automatic model checkpointing

## Files Changed

| File | Change |
|------|--------|
| `api_true_fl.py` | **New** - TRUE FL API (privacy-preserving, server only aggregates) |
| `fl_client.py` | **New** - Client that trains locally, sends only weights |
| `api_full_fl.py` | New - Centralized FL API for quick testing |
| `run_with_s3.py` | New - S3 client script with boto3 |
| `test_true_fl.py` | **New** - End-to-end test for TRUE FL |
| `framework_adapters.py` | Existing - Used for model parameter handling |
| `model.py` | Existing - Neural network architecture |
| `requirements.txt` | Updated - Added fastapi, uvicorn, boto3, pandas |

## Usage

### Option 1: Direct File Upload

```bash
curl -X POST "http://localhost:8000/fl/run" \
  -F "model_a=@model_a.pth" \
  -F "dataset_a=@dataset_a.csv" \
  -F "model_b=@model_b.pth" \
  -F "dataset_b=@dataset_b.csv" \
  -F "rounds=3" \
  -F "epochs=5"
```

### Option 2: S3 URLs

```bash
curl -X POST "http://localhost:8000/fl/run-s3" \
  -H "Content-Type: application/json" \
  -d '{
    "model_a_url": "https://bucket.s3.amazonaws.com/model_a.pth",
    "dataset_a_url": "https://bucket.s3.amazonaws.com/dataset_a.csv",
    "model_b_url": "https://bucket.s3.amazonaws.com/model_b.pth",
    "dataset_b_url": "https://bucket.s3.amazonaws.com/dataset_b.csv",
    "rounds": 3,
    "epochs": 5
  }'
```

### Option 3: Python Script

```bash
python run_with_s3.py
```

## Configuration

Create a `.env` file:

```
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_REGION=ap-south-1
AWS_BUCKET_NAME=your-bucket
AWS_PREFIX=your-prefix
FL_API_URL=http://localhost:8000
```

## Dependencies Added

```
fastapi>=0.109.0
uvicorn>=0.27.0
python-multipart>=0.0.6
requests>=2.31.0
boto3>=1.34.0
pandas>=2.0.0
python-dotenv>=1.0.0
```

## How TRUE FL Works (Privacy-Preserving)

```
┌─────────────────────┐                      ┌─────────────────────┐
│      CLIENT A       │                      │      CLIENT B       │
│                     │                      │                     │
│  Local Dataset A    │                      │  Local Dataset B    │
│  (NEVER SHARED!)    │                      │  (NEVER SHARED!)    │
│         │           │                      │         │           │
│         ▼           │                      │         ▼           │
│  ┌─────────────┐    │                      │  ┌─────────────┐    │
│  │ Train Local │    │                      │  │ Train Local │    │
│  └──────┬──────┘    │                      │  └──────┬──────┘    │
│         │           │                      │         │           │
└─────────┼───────────┘                      └─────────┼───────────┘
          │                                            │
          │  Only weights                Only weights  │
          │  (no data!)                   (no data!)   │
          │                                            │
          └──────────────┬─────────────────────────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │     API SERVER       │
              │                      │
              │  FedAvg Aggregation  │
              │  (just math on       │
              │   weights!)          │
              │                      │
              └──────────┬───────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │  merged_weights.npz  │
              └──────────────────────┘
                         │
          ┌──────────────┴──────────────┐
          │                             │
          ▼                             ▼
    ┌───────────┐                 ┌───────────┐
    │  Client A │                 │  Client B │
    │  downloads│                 │  downloads│
    │  & trains │                 │  & trains │
    │  locally  │                 │  locally  │
    └───────────┘                 └───────────┘
          │                             │
          └─────── Next Round ──────────┘
```

**Key Privacy Guarantees:**
- Raw training data NEVER leaves clients
- Server only sees model weights (gradients)
- Weighted averaging based on sample counts

## Testing

### TRUE FL (Privacy-Preserving)

1. Start the TRUE FL server:
```bash
python api_true_fl.py
```

2. In separate terminals, run clients:
```bash
# Terminal 2 - Client A
python fl_client.py --job-id <JOB_ID> --client-id clientA \
    --model model_a.pth --data my_private_data.csv

# Terminal 3 - Client B  
python fl_client.py --job-id <JOB_ID> --client-id clientB \
    --model model_b.pth --data my_other_data.csv
```

3. Or run the automated test:
```bash
python test_true_fl.py
```

### Centralized FL (Quick Testing)

1. Start the centralized API:
```bash
python api_full_fl.py
```

2. Open Swagger UI: http://localhost:8000/docs

3. Run with S3:
```bash
python run_with_s3.py
```

## Notes

- Jobs are stored in `fl_storage/jobs/`
- Models saved in NumPy format (.npz) for framework compatibility
- Supports PyTorch models (.pth, .pt) and NumPy weights (.npz)
- TRUE FL: Training happens locally, only weights sent to server
- Centralized FL: Everything happens on server (for testing only)
