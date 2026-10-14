# Dev commands for the GLiNER multi-LoRA NER server. `make help` lists them.
# CI runs `make test`; the GPU image build and the stub smoke stay in their own CI jobs.

IMAGE     ?= gliner:local
DEV_IMAGE ?= gliner-dev:local
PORT      ?= 8000
ADAPTERS  ?= $(CURDIR)/synthetic_adapters
BASE_URL  ?= http://localhost:$(PORT)
CHART     := helm/gliner-ner

.DEFAULT_GOAL := help
.PHONY: help setup test check-python lint run run-dev build build-dev smoke

help: ## List the targets
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

setup: ## Install the local Python env (uv sync)
	uv sync

test: check-python lint ## Everything CI checks without Docker: Python compiles, shell syntax, Helm chart

check-python: ## Compile every tracked .py file and syntax-check the smoke script
	python3 -c 'import sys; [compile(open(f).read(), f, "exec") for f in sys.argv[1:]]' $$(git ls-files '*.py')
	bash -n scripts/smoke_multi_lora.sh

lint: ## helm lint, and render the chart with the value combinations in use
	helm lint $(CHART)
	helm template ci $(CHART) >/dev/null
	helm template ci $(CHART) --set ingress.enabled=true >/dev/null
	helm template ci $(CHART) --set serviceAccount.create=true >/dev/null
	helm template ci $(CHART) --set serviceAccount.eks.iamRoleArn=arn:aws:iam::123456789012:role/s3-sync-role >/dev/null
	helm template ci $(CHART) --set serviceAccount.gke.gcpServiceAccount=gliner@my-project.iam.gserviceaccount.com >/dev/null
	helm template ci $(CHART) --set adapter.persistence.enabled=true --set adapter.persistence.existingClaim=gliner-adapters >/dev/null
	helm template ci $(CHART) --set adapter.persistence.enabled=true --set adapter.region=us-east4 \
	  | grep -q 'value: "/app/data/gliner/us-east4"'

build: ## Build the GPU production image (Dockerfile.multi-lora) as $(IMAGE)
	docker build -f Dockerfile.multi-lora -t $(IMAGE) .

build-dev: ## Build the CPU stub image (Dockerfile.multi-lora-dev) as $(DEV_IMAGE), what CI smokes
	docker build -f Dockerfile.multi-lora-dev -t $(DEV_IMAGE) .

run: ## Run the GPU image on :$(PORT), adapters mounted from $(ADAPTERS)
	docker run --gpus all --rm -p $(PORT):8000 -v "$(ADAPTERS):/app/adapters:ro" \
	  -e GLINER_MULTI_LORA_ADAPTER_DIR=/app/adapters $(IMAGE)

run-dev: ## Run the CPU stub image on :$(PORT)
	docker run --rm -p $(PORT):8000 $(DEV_IMAGE)

smoke: ## Read-only calls (/health, /ner, /tag) against a running server at BASE_URL=$(BASE_URL)
	BASE_URL=$(BASE_URL) bash scripts/smoke_multi_lora.sh
