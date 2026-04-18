"""Deploy CircuitLens to Hugging Face Inference Endpoints.

Usage:
    export HF_TOKEN=hf_xxxxx
    python deploy_hf_endpoint.py

Requires the Docker image to be available at GHCR:
    ghcr.io/ghiremat/circuitlens-inference-audit:latest
"""

import os
import sys

from huggingface_hub import create_inference_endpoint

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    print("ERROR: Set HF_TOKEN environment variable first")
    print("  Get one at: https://huggingface.co/settings/tokens")
    sys.exit(1)

ENDPOINT_NAME = "circuitlens-inference-audit"
NAMESPACE = os.environ.get("HF_NAMESPACE", "ghiremat")
IMAGE_URL = "ghcr.io/ghiremat/circuitlens-inference-audit:latest"

env_vars = {
    "DATABASE_URL": os.environ.get("DATABASE_URL", ""),
    "NVIDIA_API_KEY": os.environ.get("NVIDIA_API_KEY", ""),
    "INTERNAL_API_SECRET": os.environ.get("INTERNAL_API_SECRET", "circuitlens-internal-2026"),
    "HF_TOKEN": HF_TOKEN,
}

missing = [k for k, v in env_vars.items() if not v and k != "HF_TOKEN"]
if missing:
    print(f"WARNING: Missing env vars (will need to set in HF dashboard): {missing}")

print(f"Creating HF Inference Endpoint: {ENDPOINT_NAME}")
print(f"  Namespace: {NAMESPACE}")
print(f"  Image: {IMAGE_URL}")
print(f"  GPU: nvidia-l4 (24GB VRAM)")
print(f"  Region: us-east-1")

try:
    endpoint = create_inference_endpoint(
        name=ENDPOINT_NAME,
        namespace=NAMESPACE,
        repository=None,
        framework="custom",
        task="custom",
        accelerator="gpu",
        vendor="aws",
        region="us-east-1",
        instance_size="x1",
        instance_type="nvidia-l4",
        min_replica=0,
        max_replica=1,
        custom_image={
            "health_route": "/health",
            "port": 8080,
            "url": IMAGE_URL,
        },
        type="protected",
        token=HF_TOKEN,
    )
    print(f"\nEndpoint created: {endpoint.url}")
    print(f"Status: {endpoint.status}")
    print(f"Dashboard: https://ui.endpoints.huggingface.co/{NAMESPACE}/endpoints/{ENDPOINT_NAME}")
    print("\nWaiting for endpoint to become ready (this may take 5-10 minutes)...")
    endpoint.wait(timeout=600)
    print(f"\nEndpoint is READY at: {endpoint.url}")

except Exception as e:
    print(f"\nFailed to create endpoint: {e}")
    print("\nYou can manually create the endpoint at:")
    print("  https://ui.endpoints.huggingface.co/new")
    print(f"  Image URL: {IMAGE_URL}")
    print(f"  Port: 8080")
    print(f"  Health route: /health")
    print(f"  Instance: nvidia-l4")
    sys.exit(1)
