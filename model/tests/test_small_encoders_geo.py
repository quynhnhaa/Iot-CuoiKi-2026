import sys
from pathlib import Path
import torch
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_small_encoders_geo import SmallEncoderGeo, EncoderViews


@pytest.mark.parametrize('name,size',[('dinov2_small',336),('mobileclip2_s0',256)])
def test_encoder_forward_reload_geometry_and_no_text(name,size):
    torch.set_num_threads(2)
    net=SmallEncoderGeo(name,3,pretrained=False).eval()
    x=torch.rand(1,3,size,size);g=torch.randn(1,6)
    with torch.no_grad():a=net(x,g);changed=net(x,g+2)
    other=SmallEncoderGeo(name,3,pretrained=False).eval();other.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():b=other(x,g)
    assert a.shape==(1,3) and torch.equal(a,b) and not torch.allclose(a,changed)
    assert not any('text' in k or 'token_embedding' in k for k in net.state_dict())
    if name=='dinov2_small':
        assert not any(p.requires_grad for p in net.backbone.blocks[0].parameters())
        assert all(p.requires_grad for p in net.backbone.blocks[-1].parameters())


def test_mobileclip_input_rgb_range_and_native_size(tmp_path):
    import numpy as np
    from PIL import Image
    path=tmp_path/'pill.png';Image.new('RGB',(120,80),(255,128,0)).save(path)
    rows=[dict(crop_path=str(path),class_id='7',img_w='400',img_h='300',crop_left='10',crop_top='20',crop_right='130',crop_bottom='100')]
    ds=EncoderViews(rows,[7],np.zeros(6,np.float32),np.ones(6,np.float32),encoder='mobileclip2_s0')
    x,g,y,_=ds[0]
    assert x.shape==(3,256,256) and float(x.min())>=0 and float(x.max())<=1
    assert torch.allclose(x[:,128,128],torch.tensor([1.,128/255,0.]))
