.PHONY: install test lint split baseline train demo toy toy-train
install:
	pip install -e ".[demo,dev]"
test:
	pytest -q
lint:
	ruff check src tests
split:
	python -m stylo.data.split --meta data/metadata.csv --out data/splits
baseline:
	python -m stylo.models.baseline --config configs/default.yaml
train:
	python -m stylo.models.train --config configs/default.yaml
demo:
	streamlit run app/streamlit_app.py
toy:
	python -m stylo.data.toy --out data/toy
	python -m stylo.data.split --meta data/toy/metadata.csv --out data/toy/splits
	python -m stylo.models.baseline --config configs/toy.yaml
toy-train:
	python -m stylo.models.train --config configs/toy.yaml
