.PHONY: install data train run clean

install:
	pip install -r requirements.txt

data:
	python src/generate_data.py

train: data
	python src/train.py

run: train
	streamlit run app.py

clean:
	rm -rf data/ models/ assets/ __pycache__/ src/__pycache__/
