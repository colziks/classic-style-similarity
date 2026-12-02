from stylo.data.dataset import load_chunks
from stylo.data.split import assert_no_leakage, split_by_work
from stylo.data.toy import generate_toy_corpus
from stylo.models.baseline import run_baseline


def _prepare(tmp_path):
    meta = generate_toy_corpus(tmp_path / "toy", n_works=6)
    split = split_by_work(meta)
    assert_no_leakage(split)
    split.to_csv(tmp_path / "works_split.csv", index=False)
    return str(tmp_path / "works_split.csv")


def test_chunks_do_not_cross_splits(tmp_path):
    csv = _prepare(tmp_path)
    tr, te = load_chunks(csv, "train", 4, 4, 100), load_chunks(csv, "test", 4, 4, 100)
    assert len(tr) and len(te)
    assert set(tr.work_id).isdisjoint(te.work_id)
    assert set(tr.author) == set(te.author)  # никто не потерян из-за min_chars


def test_baseline_beats_chance_on_toy(tmp_path):
    _prepare(tmp_path)
    cfg = {"data": {"splits_dir": str(tmp_path), "chunk_sentences": 4, "chunk_stride": 4,
                    "min_chunk_chars": 100}, "inference": {"top_k": 3}}
    res = run_baseline(cfg)
    assert res["chunk"]["accuracy"] > 0.6  # шанс = 0.33
