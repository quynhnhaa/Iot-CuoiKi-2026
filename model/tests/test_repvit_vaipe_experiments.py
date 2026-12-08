import sys
from pathlib import Path
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_repvit_vaipe_experiments import RepViTGeo, pooled_attention, initial_for_variant


def test_attention_weights_normalized_and_gradients_reach_map_and_scorer():
    features=torch.randn(2,112,12,12,requires_grad=True)
    scores=torch.randn(2,1,12,12,requires_grad=True)
    pooled,weights=pooled_attention(features,scores)
    assert pooled.shape==(2,112)
    assert torch.allclose(weights.flatten(2).sum(-1),torch.ones(2,1))
    pooled.square().mean().backward()
    assert features.grad is not None and scores.grad is not None
    uniform,_=pooled_attention(features,torch.zeros_like(scores))
    assert torch.allclose(uniform,features.mean((2,3)),atol=1e-6)


def test_three_variants_share_backbone_and_common_head_initialization():
    torch.set_num_threads(2);torch.manual_seed(42)
    template=RepViTGeo(11,'detail',pretrained=False).state_dict()
    previous=0
    for variant in ['baseline','multiscale','detail']:
        model=RepViTGeo(11,variant,pretrained=False)
        model.load_state_dict(initial_for_variant(model,template),strict=True)
        for key,value in model.state_dict().items():assert torch.equal(value,template[key])
        params=sum(p.numel() for p in model.parameters());assert params>previous;previous=params


@pytest.mark.parametrize('variant',['baseline','multiscale','detail'])
def test_repvit_two_inputs_forward_reload_and_geometry_matters(variant):
    torch.set_num_threads(2)
    net=RepViTGeo(3,variant,pretrained=False).eval()
    x=torch.rand(2,3,336,336);g=torch.randn(2,6)
    with torch.no_grad():a=net(x,g);changed=net(x,g+3)
    other=RepViTGeo(3,variant,pretrained=False).eval();other.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():b=other(x,g)
    assert a.shape==(2,3) and torch.equal(a,b)
    assert not torch.allclose(a,changed)
