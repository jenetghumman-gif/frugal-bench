"""Run Frugal Bench on a few synthetic scenarios and write docs/results.json for the browser demo."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from frugal_bench import make_sample, run_benchmark  # noqa: E402

SCENARIOS = [
    ("clean", "Clean reviews, 800 rows", 800, 0.03),
    ("noisy", "Noisy labels, 800 rows", 800, 0.15),
    ("large", "Larger set, 8,000 rows", 8000, 0.08),
]


def main() -> None:
    out = []
    for key, label, n, noise in SCENARIOS:
        texts, labels = make_sample(n=n, seed=1, noise=noise)
        results = run_benchmark(texts, labels, repeats=5)
        out.append({"key": key, "label": label, "rows": n, "noise": noise,
                    "models": [asdict(r) for r in results]})
    Path("docs").mkdir(exist_ok=True)
    Path("docs/results.json").write_text(json.dumps(out, indent=1))
    print("wrote docs/results.json")


if __name__ == "__main__":
    main()
