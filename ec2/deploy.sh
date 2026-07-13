#!/bin/bash
set -euo pipefail

VERSION="$1"
REGION="us-east-1"
ECR_REGISTRY="840032438313.dkr.ecr.us-east-1.amazonaws.com"
REPO="persona-rag"
IMAGE="$ECR_REGISTRY/$REPO:$VERSION"

echo "Deploying $IMAGE ..."

# Authenticate Docker to ECR - the EC2 instance role (not a stored password)
# provides these credentials, valid for 12 hours.
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ECR_REGISTRY"

docker pull "$IMAGE"

# Fetch secrets fresh from Parameter Store on every deploy, rather than
# baking them into a systemd unit or leaving them sitting in a file on disk.
DB_CREDENTIALS_JSON=$(aws ssm get-parameter \
  --name /persona-rag/dev/db-credentials --with-decryption \
  --query Parameter.Value --output text --region "$REGION")

GOOGLE_API_KEY=$(aws ssm get-parameter \
  --name /persona-rag/dev/google-api-key --with-decryption \
  --query Parameter.Value --output text --region "$REGION")

# Stop and remove the currently running container, if any. The `|| true`
# means "don't fail this script if there's nothing running yet" - important
# for the very first deploy.
docker stop persona-rag-app || true
docker rm persona-rag-app || true

# DOC_LIMIT caps how many dataset rows get indexed. This matters a lot here:
# without it, a fresh/empty database triggers indexing of the FULL ~900K-row
# dataset, which will OOM-kill this container on a t3.micro's 1GB of RAM.
# Raise or remove this once you move to a larger instance type.
docker run -d \
  --name persona-rag-app \
  --restart unless-stopped \
  -p 80:8080 \
  -e DB_CREDENTIALS_JSON="$DB_CREDENTIALS_JSON" \
  -e GOOGLE_API_KEY="$GOOGLE_API_KEY" \
  -e PARQUET_PATH="hf://datasets/nvidia/Nemotron-Personas-Vietnam/data/train-00000-of-00001.parquet" \
  -e TOP_K=3 \
  -e DOC_LIMIT=160 \
  "$IMAGE"

# Remove old, now-unused images so disk doesn't slowly fill up over many deploys.
docker image prune -f

echo "Deploy complete: $IMAGE is now running."