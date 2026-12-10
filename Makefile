UV ?= uv
PY := $(UV) run python
RANK ?= 8
RUN ?= lora-r$(RANK)
OLLAMA_MODEL ?= k8s-manifest-qwen2.5-1.5b
MODEL_PATH = $$($(PY) scripts/model_path.py)

.PHONY: setup data test test-fast eval-base train eval-tuned eval-early experiments export eval-ollama rescore report lint format clean

setup:  ## install locked dependencies (MLX only on Apple Silicon) and check kubeconform
	$(UV) sync
	@command -v kubeconform >/dev/null || echo "kubeconform missing: brew install kubeconform"

data:  ## generate data/mlx/{train,valid}.jsonl and data/examples/*.jsonl (deterministic)
	$(PY) scripts/build_dataset.py

test: data  ## every test, including the MLX/tokenizer ones (Apple Silicon + model download)
	$(UV) run pytest -q

test-fast:  ## what CI runs: no MLX, no model download
	$(UV) run pytest -q -m "not mlx"

eval-base: data  ## zero-shot and 2-shot baselines of the untuned base model
	$(PY) scripts/evaluate.py --run base-zeroshot
	$(PY) scripts/evaluate.py --run base-fewshot --few-shot

train: data  ## LoRA fine-tune (RANK=8 by default); curves + cost in results/train-$(RUN).json
	$(PY) scripts/train.py configs/lora-r$(RANK).yaml --model "$(MODEL_PATH)" \
		--out results/train-$(RUN).json

eval-tuned:  ## evaluate base + adapter with identical decoding
	$(PY) scripts/evaluate.py --run $(RUN) --adapter adapters/$(RUN)

eval-early:  ## evaluate the adapter saved after 100 of the 600 iterations
	mkdir -p adapters/lora-r8-it100
	cp adapters/lora-r8/adapter_config.json adapters/lora-r8-it100/
	cp adapters/lora-r8/0000100_adapters.safetensors adapters/lora-r8-it100/adapters.safetensors
	$(MAKE) eval-tuned RUN=lora-r8-it100

# Every step saves as it goes, so re-running `make experiments` continues after an interruption.
experiments: data  ## baselines, fine-tune and evaluations; skips finished runs
	[ -f results/base-zeroshot/summary.json ] || $(PY) scripts/evaluate.py --run base-zeroshot
	[ -f results/base-fewshot/summary.json ] || $(PY) scripts/evaluate.py --run base-fewshot --few-shot
	[ -f results/train-lora-r8.json ] || $(MAKE) train
	[ -f results/lora-r8/summary.json ] || $(MAKE) eval-tuned
	[ -f results/lora-r8-it100/summary.json ] || $(MAKE) eval-early
	$(PY) scripts/analyse.py >/dev/null
	$(PY) scripts/report.py

export:  ## fuse adapter -> safetensors, then build an Ollama model (q4_K_M) from it
	rm -rf exports/fused
	$(UV) run mlx_lm.fuse --model "$(MODEL_PATH)" --adapter-path adapters/$(RUN) \
		--save-path exports/fused
	cd exports && ollama create $(OLLAMA_MODEL) -f Modelfile --quantize q4_K_M

eval-ollama:  ## evaluate the exported q4_K_M model (needs `ollama serve`)
	$(PY) scripts/eval_ollama.py --model $(OLLAMA_MODEL) --run ollama-q4km

rescore:  ## re-score saved predictions after a scorer change (no model needed)
	$(PY) scripts/rescore.py

report:  ## results/RESULTS.md from every results/*/summary.json
	$(PY) scripts/analyse.py >/dev/null
	$(PY) scripts/report.py

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

clean:
	rm -rf .pytest_cache .ruff_cache data/mlx data/examples
	find . -name __pycache__ -not -path "./.venv/*" -prune -exec rm -rf {} +
