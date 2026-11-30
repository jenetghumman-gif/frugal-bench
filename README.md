# Frugal Bench

Find the greenest text-classification model that is still accurate enough for
your data.

Give it labeled text and an accuracy target. It trains several models on the
same split, measures accuracy, speed and estimated CO2 for each, marks the
"frugal frontier" (models nothing else beats on both accuracy and emissions), and
recommends the cheapest model that hits your target.

Inspired by my honours research, *Frugal AI for Climate Change* (University of
Ottawa, CSI4900, with Serena Iyoha), which compared dozens of models by hand.
This turns that comparison into a repeatable tool, and runs every model on the
same machine in the same session, which fixes the hardware mismatch that paper
listed as a limitation.

## Live demo

`docs/index.html` is a self-contained browser demo. Upload a CSV (text column and label column) and it benchmarks Naive Bayes, logistic regression and a linear SVM in your browser (JavaScript versions of the Python models), recommends the cheapest model that meets your accuracy target, estimates the energy of Transformers and LLMs from model size and text length (accuracy you enter joins the chart), and suggests Hugging Face models from a built-in shortlist based on your data's size, labels, text length and language. The built-in sample results come from `scripts/export_results.py`. Publish `docs/` with GitHub Pages.

## Run it

```
pip install -e ".[app,dev]"
pytest
streamlit run app.py
```

```python
from frugal_bench import Point, frontier, make_sample, pick, run_benchmark

texts, labels = make_sample()
results = run_benchmark(texts, labels, repeats=3)
points = [Point(r.name, r.accuracy, r.co2_g) for r in results]
print(frontier(points), pick(points, min_accuracy=0.85))
```

## How the numbers work

- Energy is estimated as runtime times an assumed 15 W power draw, unless
  CodeCarbon is installed and switched on. Emissions use a world-average grid
  intensity of 475 gCO2e/kWh, the same fallback CodeCarbon uses.
- These are estimates for comparing models on one machine. They are not
  lab measurements, and shared hosting makes them noisy. Each model runs
  several times and the spread is reported.
- Very short runs are hard for CodeCarbon to measure, so the default
  method is the runtime estimate.

## Optional Hugging Face model

`pip install -e ".[hf]"` adds a sentence-embedding candidate (MiniLM plus
logistic regression). It is not part of the automated tests.

## Roadmap

- More candidates: distilled, pruned and quantized transformers
- Reference points for large models, clearly marked as published numbers
- Zero-shot models for data with no labels
