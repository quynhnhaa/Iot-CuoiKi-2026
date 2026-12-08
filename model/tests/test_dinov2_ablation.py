import sys
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from dinov2_50class_ablation import classification_loss, supervised_contrastive_loss, audit_splits, geometry_input


def test_balanced_softmax_is_ce_when_counts_equal():
    z = torch.tensor([[2., -1.], [-2., 3.]], requires_grad=True)
    y = torch.tensor([0, 1])
    actual = classification_loss(z, y, torch.tensor([9., 9.]), 'balanced_softmax', 0.)
    assert torch.allclose(actual, F.cross_entropy(z, y))


def test_balanced_softmax_adjustment_and_gradient():
    z = torch.randn(4, 3, requires_grad=True)
    y = torch.tensor([0, 1, 2, 0])
    counts = torch.tensor([100., 10., 1.])
    loss = classification_loss(z, y, counts, 'balanced_softmax', 0.)
    assert torch.allclose(loss, F.cross_entropy(z + counts.log(), y))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_supcon_handles_unique_labels_and_positives():
    x = torch.randn(4, 2, 12, requires_grad=True)
    loss = supervised_contrastive_loss(x, torch.arange(4))
    assert torch.isfinite(loss) and loss >= 0
    loss.backward()
    assert torch.isfinite(x.grad).all()
    same = torch.tensor([[[1., 0.], [1., 0.]], [[0., 1.], [0., 1.]]])
    wrong = same.clone(); wrong[:, 1] = wrong.flip(0)[:, 1]
    assert supervised_contrastive_loss(same, torch.tensor([0, 1])) < supervised_contrastive_loss(wrong, torch.tensor([0, 1]))


def test_geometry_disabled_is_zero():
    x = torch.randn(3, 6)
    assert torch.equal(geometry_input(x, False), torch.zeros_like(x))
    assert torch.equal(geometry_input(x, True), x)


def test_split_audit_rejects_shared_group(tmp_path):
    import csv
    for split, group in [('train', 'a'), ('validation', 'a')]:
        with (tmp_path / f'{split}.csv').open('w') as f:
            w=csv.DictWriter(f, fieldnames=['group_id','image_id','crop_path','class_id'])
            w.writeheader(); w.writerow(dict(group_id=group,image_id=split,crop_path='x',class_id=1))
    with pytest.raises(ValueError, match='group'):
        audit_splits(tmp_path, splits=('train','validation'))


def test_attention_starts_as_mean_and_saved_weights_reload(monkeypatch):
    from dataclasses import replace
    from torch import nn
    from dinov2_50class_ablation import Experiment, AblationModel, load_model

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(1, 1) for _ in range(12)])
            self.norm = nn.LayerNorm(768)
        def forward_features(self, image):
            n = len(image)
            patches = torch.arange(4*768, dtype=torch.float32).reshape(1,4,768).repeat(n,1,1)/1000
            return {'x_norm_clstoken': patches[:,0], 'x_norm_patchtokens': patches}

    monkeypatch.setattr(torch.hub, 'load', lambda *args, **kwargs: TinyBackbone())
    cfg = Experiment()
    reference = AblationModel([1,2], cfg).eval()
    attention_cfg = replace(cfg, attention=True)
    modified = load_model({'classes':[1,2], 'model':reference.state_dict()}, attention_cfg, 'cpu').eval()
    images = torch.randn(2,3,14,14)
    geo = torch.randn(2,6)
    assert torch.allclose(reference(images,geo), modified(images,geo), atol=1e-5)
    restored = load_model({'classes':[1,2], 'model':modified.state_dict()}, attention_cfg, 'cpu').eval()
    assert torch.allclose(modified(images,geo), restored(images,geo), atol=1e-5)
