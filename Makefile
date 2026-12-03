install:
	pip install -r requirements-dev.txt
test:
	python -m pytest -q
eval:
	python -m eval.run_eval
run:
	uvicorn app.main:app --reload
up:
	docker compose up --build
