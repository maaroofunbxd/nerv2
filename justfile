# Dev commands for the GLiNER multi-LoRA NER server. `just --list` lists them.
# CI runs `just test`; the GPU image build and the stub smoke stay in their own CI jobs.

set dotenv-load := false

chart := "helm/gliner-ner"

# List the recipes
default:
    @just --list

# Install the local Python env
setup:
    uv sync

# Everything CI checks without Docker: Python compiles, shell syntax, Helm chart
test: check-python lint

# Compile every tracked .py file and syntax-check the smoke script
check-python:
    python3 -c 'import sys; [compile(open(f).read(), f, "exec") for f in sys.argv[1:]]' $(git ls-files '*.py')
    bash -n scripts/smoke_multi_lora.sh

# helm lint, and render the chart with the value combinations in use
lint:
    helm lint {{chart}}
    helm template ci {{chart}} >/dev/null
    helm template ci {{chart}} --set ingress.enabled=true >/dev/null
    helm template ci {{chart}} --set serviceAccount.create=true >/dev/null
    helm template ci {{chart}} --set serviceAccount.eks.iamRoleArn=arn:aws:iam::123456789012:role/s3-sync-role >/dev/null
    helm template ci {{chart}} --set serviceAccount.gke.gcpServiceAccount=gliner@my-project.iam.gserviceaccount.com >/dev/null
    helm template ci {{chart}} --set adapter.persistence.enabled=true --set adapter.persistence.existingClaim=gliner-adapters >/dev/null
    helm template ci {{chart}} --set adapter.persistence.enabled=true --set adapter.region=us-east4 | grep -q 'value: "/app/data/gliner/us-east4"'

# Build the GPU production image (Dockerfile.multi-lora)
build image="gliner:local":
    docker build -f Dockerfile.multi-lora -t {{image}} .

# Build the CPU stub image (Dockerfile.multi-lora-dev), what CI smokes
build-dev image="gliner-dev:local":
    docker build -f Dockerfile.multi-lora-dev -t {{image}} .

# Run the GPU image, adapters mounted from a local folder
run image="gliner:local" port="8000" adapters=(justfile_directory() / "synthetic_adapters"):
    docker run --gpus all --rm -p {{port}}:8000 -v "{{adapters}}:/app/adapters:ro" \
      -e GLINER_MULTI_LORA_ADAPTER_DIR=/app/adapters {{image}}

# Run the CPU stub image
run-dev image="gliner-dev:local" port="8000":
    docker run --rm -p {{port}}:8000 {{image}}

# Read-only calls (/health, /ner, /tag) against a running server
smoke base_url="http://localhost:8000":
    BASE_URL={{base_url}} bash scripts/smoke_multi_lora.sh
