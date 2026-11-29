from collections import Counter

from stylo.features.logodds import log_odds_dirichlet


def test_marker_word_ranked_first():
    a = Counter({"сей": 50, "и": 100})
    bg = Counter({"сей": 1, "и": 1000})
    assert log_odds_dirichlet(a, bg).iloc[0].token == "сей"
