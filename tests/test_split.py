import pandas as pd

from stylo.data.split import assert_no_leakage, split_by_work


def test_split_by_work_no_leakage():
    rows = [{"work_id": f"{a}_{i}", "author": a} for a in ["A", "B"] for i in range(10)]
    res = split_by_work(pd.DataFrame(rows))
    assert_no_leakage(res)
    assert set(res.split) == {"train", "val", "test"}
    assert (res.groupby("author").split.nunique() == 3).all()
