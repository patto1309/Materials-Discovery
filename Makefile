all: data train bo figures test

data:
	python -m src.data_pipeline

train:
	python -m src.train_models

bo:
	python -m src.bo_engine

figures:
	python -m src.make_figures

test:
	pytest -q

app:
	streamlit run app/streamlit_app.py
