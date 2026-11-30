import pytest

from frugal_bench import Point, frontier, make_sample, monthly_co2_kg, pick, run_benchmark
from frugal_bench.bench import measure

POINTS = [
    Point("A", 0.90, 1.0),
    Point("B", 0.90, 2.0),
    Point("C", 0.80, 0.5),
    Point("D", 0.70, 0.6),
]


def test_frontier_drops_dominated_points():
    assert frontier(POINTS) == ["A", "C"]


def test_pick_chooses_cheapest_that_is_good_enough():
    assert pick(POINTS, 0.85).name == "A"
    assert pick(POINTS, 0.75).name == "C"


def test_pick_returns_none_when_nothing_qualifies():
    assert pick(POINTS, 0.95) is None


def test_measure_falls_back_to_an_estimate():
    result, seconds, kwh, method = measure(lambda: 1 + 1)
    assert result == 2
    assert seconds > 0
    assert kwh > 0
    assert method == "estimate"


def test_sample_data_is_repeatable():
    assert make_sample(50, seed=1) == make_sample(50, seed=1)


def test_benchmark_runs_every_model_on_the_same_split():
    texts, labels = make_sample(300)
    results = run_benchmark(texts, labels, repeats=1)
    assert len(results) >= 3
    for r in results:
        assert 0.6 < r.accuracy <= 1.0
        assert r.co2_g > 0
        assert r.co2_g_min <= r.co2_g <= r.co2_g_max
        assert r.method in {"estimate", "codecarbon"}


def test_benchmark_rejects_bad_input():
    with pytest.raises(ValueError):
        run_benchmark(["a"] * 30, ["x"] * 30)
    with pytest.raises(ValueError):
        run_benchmark(["a", "b"], ["x", "y"])


def test_monthly_estimate_scales_with_volume():
    texts, labels = make_sample(200)
    r = run_benchmark(texts, labels, repeats=1)[0]
    assert monthly_co2_kg(r, 2_000_000) == pytest.approx(2 * monthly_co2_kg(r, 1_000_000))
