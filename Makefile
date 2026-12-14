# Offline by default. Targets that spend subscription quota say so and need LIVE=1.
PY ?= python3
RUN = PYTHONPATH=. $(PY) -m rsi_race.cli

setup:            ## venv + pinned deps
	$(PY) -m venv .venv && .venv/bin/pip install -q -e . pytest
	@echo "then: source .venv/bin/activate"

data:             ## download + verify HPO-B (261 MB) and Quick-Tune, extract tables (skips if already built)
	@ls data/tables/hpob >/dev/null 2>&1 || ($(RUN) data --hpob)
	@ls data/tables/quicktune >/dev/null 2>&1 || (./scripts/fetch_quicktune.sh && $(RUN) data --quicktune)

test:             ## unit + acceptance tests (no model calls)
	PYTHONPATH=. $(PY) -m pytest -q

smoke:            ## offline end-to-end on real Quick-Tune tables with SIMULATED contestants
	$(RUN) smoke

headroom:         ## baselines only: apply the predeclared budget rule, lock hpob-core + transfer manifests
	$(RUN) headroom --name hpob-core --bench hpob
	$(RUN) manifest --name quicktune-transfer --bench quicktune --lock
	$(RUN) tune-baselines --manifest hpob-core

doctor:           ## isolation canary + CLI flag checks (no model calls)
	$(RUN) doctor

probe:            ## one tiny PONG prompt per CLI (uses a little quota)
	$(RUN) doctor --probe

pilot-lab:        ## pilot = lineage 1 of the full run, one model per terminal: make pilot-lab LIVE=1 MODELS=astra
	@test "$(LIVE)" = "1" || (echo "calls live models: add LIVE=1"; exit 2)
	$(RUN) run --config configs/full.yaml --live --models $(MODELS) --lineages 1

score-pilot:      ## after all pilot terminals finish: scores lineage 1 on SELECTION only (test stays sealed)
	$(RUN) final --run-dir runs/full --split selection --allow-incomplete
	$(RUN) render --run-dir runs/full --no-video

full:             ## 100 requests (4 models x 5 lineages x 5 generations), sequential. LIVE=1 required.
	@test "$(LIVE)" = "1" || (echo "full run calls live models: run 'make full LIVE=1'"; exit 2)
	$(RUN) run --config configs/full.yaml --live
	$(RUN) final --run-dir runs/full --transfer quicktune-transfer
	$(RUN) render --run-dir runs/full

full-lab:         ## lineages 2-5 (lineage 1 is reused), one model per terminal: make full-lab LIVE=1 MODELS=astra
	@test "$(LIVE)" = "1" || (echo "calls live models: add LIVE=1"; exit 2)
	$(RUN) run --config configs/full.yaml --live --models $(MODELS)

score-full:       ## after all terminals finish: freezes, opens test ONCE, scores, writes visuals (no model calls)
	$(RUN) final --run-dir runs/full --split test --transfer quicktune-transfer
	$(RUN) render --run-dir runs/full

transfer-estimate: ## GPU cost of the real-GPU recipe table (no GPU needed)
	$(RUN) transfer-estimate

gpu-replay:       ## after scp'ing data/transfer/gpt_table.csv back: replay frozen agents on real GPT runs (CPU, seconds)
	$(RUN) transfer-replay --table data/transfer/gpt_table.csv --run-dir runs/full

.PHONY: setup data test smoke headroom doctor probe pilot-lab full full-lab score-pilot score-full transfer-estimate gpu-replay
