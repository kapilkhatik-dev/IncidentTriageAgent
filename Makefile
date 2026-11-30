.PHONY: ingest eval eval-bm25 eval-semantic eval-hybrid eval-classify api

ingest:
	python -m src.ingestion.loader

eval:
	python -m src.evaluation.eval

eval-bm25:
	python -m src.evaluation.eval --mode bm25

eval-semantic:
	python -m src.evaluation.eval --mode semantic

eval-hybrid:
	python -m src.evaluation.eval --mode hybrid

eval-classify:
	python -m src.evaluation.eval --classify

api:
	uvicorn src.api.main:app --port 8000
