.PHONY: test parse detect index eval tables clean

test:
	pytest -q

parse:
	python3 -m parsing.eval_parsing

detect:
	python3 -m detection.eval_detection

index:
	python3 -m retrieval.build_index

eval:
	python3 -m evaluation.run_experiments --exp E3 E4 E5 E6 --seeds 42 43 44

tables:
	python3 -m evaluation.make_tables

clean:
	rm -rf __pycache__ */__pycache__ .pytest_cache
