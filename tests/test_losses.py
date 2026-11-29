import pytest

torch = pytest.importorskip("torch")
from stylo.models.losses import supcon_loss  # noqa: E402


def test_supcon_lower_for_clustered():
    labels = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1., 0.], [.9, .1], [0., 1.], [.1, .9]])
    bad = torch.tensor([[1., 0.], [0., 1.], [.9, .1], [.1, .9]])
    assert supcon_loss(good, labels) < supcon_loss(bad, labels)
