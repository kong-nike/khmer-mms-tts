# ============================================================================
# Makefile -- one command per pipeline stage. This is the entry point your
# supervisor remembers: `make train S=s4_19h`.
# ----------------------------------------------------------------------------
# S : subset config name (without .yaml). Default s4_19h.
# STEP : checkpoint step for export/infer/eval. Default 100000.
# ============================================================================

S    ?= s4_19h
STEP ?= 100000
CFG  := configs/$(S).yaml
PY   := python

.PHONY: help install prepare analyze env train export infer evaluate monitor viz clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## pip install -r requirements.txt
	$(PY) -m pip install -r requirements.txt

prepare: ## Build S1-S4 subsets + train/val/test splits + manifest
	$(PY) -m khmer_tts.dataset.prepare --config $(CFG)

analyze: ## Run statistics, lexical diversity, IPA, phoneme frequency
	$(PY) -m khmer_tts.dataset.analyze --config $(CFG)

env: ## Clone upstream, build MAS, convert discriminator, apply patches
	$(PY) -m khmer_tts.train.environment --config $(CFG)

train: ## Launch VITS fine-tuning (accelerate launch)
	$(PY) -m khmer_tts.train.run --config $(CFG)

export: ## Fold weight_norm + strip discriminator from checkpoint-$(STEP)
	$(PY) -m khmer_tts.export --config $(CFG) --step $(STEP)

infer: ## Generate speech from a sample text (demo)
	$(PY) -m khmer_tts.infer --config $(CFG) --step $(STEP)

evaluate: ## Mel Cepstral Distortion vs shared test set
	$(PY) -m khmer_tts.evaluate --config $(CFG) --step $(STEP)

monitor: ## Parse TensorBoard logs, render loss / LR curves
	$(PY) -m khmer_tts.monitor --config $(CFG)

viz: ## Render publication-grade figures
	$(PY) -m khmer_tts.visualize --config $(CFG)

clean: ## Remove local HF dataset caches + training json (keeps checkpoints)
	rm -rf $(shell $(PY) -c "from khmer_tts.config import load_config; c=load_config('$(CFG)'); print(c['paths']['local_train'], c['paths']['local_eval'], c['paths']['train_config_json'])")
