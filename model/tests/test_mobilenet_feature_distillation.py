import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_mobilenet_feature_distillation import feature_alignment_loss, FeatureViews


def test_feature_loss_matches_cosine_and_detaches_teacher():
    x=torch.tensor([[1.,2.,3.],[3.,1.,2.]],requires_grad=True)
    teacher=torch.tensor([[3.,2.,1.],[2.,3.,1.]],requires_grad=True)
    loss=feature_alignment_loss(x,teacher)
    expected=(1-torch.nn.functional.cosine_similarity(x,teacher.detach(),dim=-1)).mean()
    assert torch.allclose(loss,expected)
    assert torch.allclose(loss,feature_alignment_loss(x*4,teacher*2))
    loss.backward()
    assert x.grad is not None and teacher.grad is None


def test_feature_loss_zero_for_identical_nonzero_vectors():
    x=torch.randn(4,512)
    assert feature_alignment_loss(x,x).item()==pytest.approx(0,abs=1e-6)


def test_feature_cache_matches_same_row_and_augmented_view(tmp_path):
    import numpy as np
    from PIL import Image
    from train_mobilenet_vaipe_distillation import Views
    path=tmp_path/'pill.png';Image.new('RGB',(170,93),'pink').save(path)
    rows=[dict(crop_path=str(path),class_id='7',img_w='400',img_h='300',crop_left='10',crop_top='20',crop_right='180',crop_bottom='113')]
    mean=np.zeros(6,np.float32);std=np.ones(6,np.float32)
    base=Views(rows,[7],mean,std,view=1,seed=42,student=True,student_size=336)
    cache=np.arange(2*1*512,dtype=np.float32).reshape(2,1,512)
    ds=FeatureViews(base,cache)
    x,g,y,f=ds[0];bx,bg,by,_=base[0]
    assert torch.equal(x,bx) and torch.equal(g,bg) and y==by
    assert torch.equal(f,torch.from_numpy(cache[1,0]))
    assert ds.student is True
