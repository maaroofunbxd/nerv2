#!/usr/bin/env python3
"""Download LoRA adapter files from S3 into a local PVC-mounted directory."""

from __future__ import annotations

import argparse
import logging
import os

import boto3
from botocore.exceptions import ClientError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("s3_to_pvc")

LORA_FILENAMES = ["README.md", "adapter_config.json", "adapter_model.safetensors"]


def download_lora_adapters(
    client_name: str,
    deployment_id: str,
    bucket_name: str,
    local_root: str,
) -> bool:
    s3_client = boto3.client("s3")
    local_dir = os.path.join(local_root, client_name)
    os.makedirs(local_dir, exist_ok=True)

    logger.info(
        "Downloading adapter files for client=%s deployment=%s",
        client_name,
        deployment_id,
    )

    success_count = 0
    for filename in LORA_FILENAMES:
        s3_key = f"gliner-ner-models/{deployment_id}/model/lora_adapter/{filename}"
        dest_path = os.path.join(local_dir, filename)
        try:
            logger.info("Downloading %s -> %s", s3_key, dest_path)
            s3_client.download_file(bucket_name, s3_key, dest_path)
            success_count += 1
        except ClientError as exc:
            logger.error("Failed to download %s for %s: %s", filename, client_name, exc)

    if success_count == len(LORA_FILENAMES):
        logger.info("Successfully populated %s", local_dir)
        return True
    return False

#this is to be updated since the new adapters are in a different folder structure which depends on the region now

def main() -> None:
    parser = argparse.ArgumentParser(description="Download GLiNER LoRA adapters from S3 to PVC path")
    parser.add_argument("--bucket", default="unbxd-des", help="S3 bucket name")
    parser.add_argument(
        "--local-root",
        default="/mnt/adapters/gliner",
        help="Local root directory (PVC mount)",
    )
    parser.add_argument("--client-name", required=True, help="Site / client folder name")
    parser.add_argument("--deployment-id", required=True, help="S3 deployment id under gliner-ner-models/")
    args = parser.parse_args()

    ok = download_lora_adapters(
        client_name=args.client_name,
        deployment_id=args.deployment_id,
        bucket_name=args.bucket,
        local_root=args.local_root,
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
