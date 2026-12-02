import numpy as np

from stylo.eval import aggregate_by_work, compute_metrics, cosine_scores, evaluate


def test_recall_at_k_and_accuracy():
    classes = ["a", "b", "c"]
    scores = np.array([[.7, .2, .1], [.1, .3, .6], [.5, .4, .1]])
    m = compute_metrics(scores, ["a", "b", "b"], classes, k=2)
    assert abs(m["accuracy"] - 1 / 3) < 1e-9
    assert m["recall@2"] == 1.0  # третий: b во втором месте


def test_work_level_aggregation_fixes_noisy_chunks():
    classes = ["a", "b"]
    scores = np.array([[.9, .1], [.4, .6], [.8, .2]])  # чанк 2 ошибочный
    res = evaluate(scores, ["a"] * 3, ["w1"] * 3, classes, k=1)
    assert res["chunk"]["accuracy"] < 1.0 and res["work"]["accuracy"] == 1.0


def test_cosine_scores_shape_and_range():
    s = cosine_scores(np.random.rand(5, 8), np.random.rand(3, 8))
    assert s.shape == (5, 3) and (s <= 1 + 1e-9).all()
