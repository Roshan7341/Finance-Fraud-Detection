.PHONY: data train serve test

data:
	python -m src.gen_synth_data

train: data
	python -m src.train

serve:
	uvicorn api.app:app --reload --host 0.0.0.0 --port 8000

test:
	pytest -q
