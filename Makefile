.PHONY: test validate validate-stats demo sweep clean
PY := python

test:            ## fast unit tests, no data, no weights
	$(PY) -m pytest -q

validate:        ## calibration audit: false-warning rate vs nominal (seconds)
	$(PY) tests/validate_monitor.py

validate-stats:  ## coverage audit: patient-level vs window-level CIs
	$(PY) tests/validate_stats.py

demo:            ## end-to-end spine on synthetic EEG with real checkpoints
	$(PY) scripts/demo_spine.py $(CKPT)

reproduce: test validate validate-stats demo   ## everything that runs without the corpus

clean:
	rm -rf .pytest_cache **/__pycache__
