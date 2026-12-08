import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_captured_small_encoders import adapt_model, CapturedDataset, CLASSES
from train_small_encoders_geo import SmallEncoderGeo


@pytest.mark.parametrize('encoder',['dinov2_small','mobileclip2_s0'])
def test_warmstart_keeps_all_vaipe_weights_except_new_head(encoder):
    torch.set_num_threads(2)
    source=SmallEncoderGeo(encoder,11,False).state_dict()
    model=adapt_model(encoder,source)
    assert model.classifier.weight.shape==(5,576)
    for name,value in source.items():
        if not name.startswith('classifier.'):assert torch.equal(value,model.state_dict()[name])
    if encoder=='dinov2_small':
        assert not any(p.requires_grad for p in model.backbone.blocks[-3].parameters())
        assert all(p.requires_grad for p in model.backbone.blocks[-1].parameters())
    else:
        assert not any(p.requires_grad for p in model.backbone.trunk.stem.parameters())
        assert all(p.requires_grad for p in model.backbone.trunk.stages[-1].parameters())


def test_captured_native_preprocessing_and_label(tmp_path):
    import numpy as np
    from PIL import Image
    path=tmp_path/'pill.png';Image.new('RGB',(170,80),(255,128,0)).save(path)
    rows=[dict(crop_path=str(path),drug_name=CLASSES[0],img_w='400',img_h='300',crop_left='10',crop_top='20',crop_right='180',crop_bottom='100')]
    ds=CapturedDataset(rows,np.zeros(6,np.float32),np.ones(6,np.float32),'mobileclip2_s0',train=False)
    x,g,y,_=ds[0]
    assert x.shape==(3,256,256) and y==0 and g.shape==(6,)
    assert 0<=float(x.min())<=float(x.max())<=1
