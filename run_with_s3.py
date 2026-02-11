"""Upload to S3 and run Federated Learning"""

import os
import boto3
import requests
import time
from dotenv import load_dotenv
from botocore.config import Config
from botocore.exceptions import ClientError

# Load .env file
load_dotenv()

# AWS Config from environment
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1")
BUCKET = os.getenv("AWS_BUCKET_NAME", "stackai-crce")
PREFIX = os.getenv("AWS_PREFIX", "ashish-test")

# FL API
API_URL = os.getenv("FL_API_URL", "http://localhost:8000")

def check_config():
    """Verify config is loaded"""
    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        print("ERROR: AWS credentials not found!")
        print("\nCreate a .env file with:")
        print("  AWS_ACCESS_KEY_ID=your_key")
        print("  AWS_SECRET_ACCESS_KEY=your_secret")
        print("  AWS_REGION=ap-south-1")
        print("  AWS_BUCKET_NAME=stackai-crce")
        print("  AWS_PREFIX=ashish-test")
        return False
    return True

def get_s3_client():
    return boto3.client(
        's3',
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=AWS_REGION,
        config=Config(signature_version='s3v4')
    )

def check_files_exist():
    """Check if files exist in S3"""
    s3 = get_s3_client()
    
    files = [
        f"{PREFIX}/model_a.pth",
        f"{PREFIX}/model_b.pth",
        f"{PREFIX}/dataset_a.csv",
        f"{PREFIX}/dataset_b.csv",
    ]
    
    print("Checking S3 files...")
    all_exist = True
    for key in files:
        try:
            s3.head_object(Bucket=BUCKET, Key=key)
            print(f"  OK: {key}")
        except ClientError as e:
            if e.response['Error']['Code'] == '404':
                print(f"  MISSING: {key}")
                all_exist = False
            else:
                print(f"  ERROR: {key} - {e}")
                all_exist = False
    
    return all_exist

def upload_files():
    """Upload local files to S3"""
    s3 = get_s3_client()
    
    files = [
        ("model_a.pth", f"{PREFIX}/model_a.pth"),
        ("model_b.pth", f"{PREFIX}/model_b.pth"),
        ("dataset_a.csv", f"{PREFIX}/dataset_a.csv"),
        ("dataset_b.csv", f"{PREFIX}/dataset_b.csv"),
    ]
    
    print("\nUploading to S3...")
    for local, s3_key in files:
        try:
            s3.upload_file(local, BUCKET, s3_key)
            print(f"  Uploaded: {local} -> s3://{BUCKET}/{s3_key}")
        except FileNotFoundError:
            print(f"  ERROR: Local file not found: {local}")
            print(f"         Run 'python create_test_data.py' first!")
            return False
        except Exception as e:
            print(f"  ERROR: {e}")
            return False
    return True

def get_presigned_urls():
    """Generate presigned URLs"""
    s3 = get_s3_client()
    
    files = {
        "model_a_url": f"{PREFIX}/model_a.pth",
        "dataset_a_url": f"{PREFIX}/dataset_a.csv",
        "model_b_url": f"{PREFIX}/model_b.pth",
        "dataset_b_url": f"{PREFIX}/dataset_b.csv",
    }
    
    urls = {}
    print("\nGenerating presigned URLs...")
    for key, s3_key in files.items():
        url = s3.generate_presigned_url(
            'get_object',
            Params={'Bucket': BUCKET, 'Key': s3_key},
            ExpiresIn=3600
        )
        urls[key] = url
        print(f"  {key}: ...{s3_key}")
    
    return urls

def run_fl():
    """Run FL with S3 URLs"""
    urls = get_presigned_urls()
    
    payload = {
        **urls,
        "rounds": 3,
        "epochs": 2,
        "lr": 0.01
    }
    
    print("\nStarting FL job...")
    try:
        resp = requests.post(f"{API_URL}/fl/run-s3", json=payload, timeout=60)
        
        if resp.status_code != 200:
            print(f"Error {resp.status_code}: {resp.text}")
            return None
        
        result = resp.json()
        job_id = result.get("job_id")
        print(f"Job started: {job_id}")
        return job_id
        
    except requests.exceptions.ConnectionError:
        print("ERROR: Cannot connect to API. Is the server running?")
        print("       Run: python api_full_fl.py")
        return None
    except Exception as e:
        print(f"ERROR: {e}")
        return None

def check_status(job_id):
    """Poll job status"""
    print("\nMonitoring job...")
    
    while True:
        try:
            resp = requests.get(f"{API_URL}/fl/status/{job_id}")
            data = resp.json()
            
            if "detail" in data:
                print(f"Error: {data['detail']}")
                return False
            
            status = data.get("status", "unknown")
            round_num = data.get("current_round", 0)
            total = data.get("num_rounds", 0)
            
            print(f"Status: {status} | Round: {round_num}/{total}")
            
            if status == "completed":
                print("\nFL Complete!")
                result = requests.get(f"{API_URL}/fl/result/{job_id}")
                with open("merged_model.npz", "wb") as f:
                    f.write(result.content)
                print("Saved: merged_model.npz")
                return True
            
            if status == "failed":
                print(f"Failed: {data.get('error')}")
                if data.get("logs"):
                    print("Logs:")
                    for log in data["logs"][-5:]:
                        print(f"  {log}")
                return False
            
            time.sleep(2)
            
        except Exception as e:
            print(f"Error checking status: {e}")
            return False

def main():
    print("="*50)
    print("S3 + Federated Learning")
    print("="*50)
    
    # Check config
    if not check_config():
        return
    
    print(f"\nBucket: {BUCKET}")
    print(f"Prefix: {PREFIX}")
    
    # Step 1: Check if files exist in S3
    if not check_files_exist():
        print("\nFiles missing! Uploading...")
        if not upload_files():
            return
    
    # Step 2: Run FL
    job_id = run_fl()
    if job_id:
        check_status(job_id)

if __name__ == "__main__":
    main()
