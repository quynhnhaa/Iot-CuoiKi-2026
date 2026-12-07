import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_mobilenet_sam import perturb_weights, restore_weights, preserve_bn_buffers


def test_sam_perturbation_norm_and_exact_restore():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));p.grad=torch.tensor([3.,4.])
    before=p.detach().clone();saved=perturb_weights([p],.05)
    assert torch.allclose(p-before,torch.tensor([.03,.04]),atol=1e-6)
    restore_weights(saved);assert torch.equal(p,before)


def test_no_grad_parameter_unchanged_and_zero_gradient_finite():
    a=torch.nn.Parameter(torch.ones(2));b=torch.nn.Parameter(torch.ones(2));b.grad=torch.zeros(2)
    saved=perturb_weights([a,b],.05)
    assert torch.equal(a,torch.ones(2)) and torch.isfinite(b).all()
    restore_weights(saved)


def test_second_pass_bn_preserves_running_stats_and_updates_once():
    bn=torch.nn.BatchNorm1d(3).train();x=torch.randn(8,3)
    bn(x);before={k:v.clone() for k,v in bn.state_dict().items()}
    with preserve_bn_buffers(bn):bn(x+10)
    assert all(torch.equal(before[k],v) for k,v in bn.state_dict().items())
    assert bn.training


def test_rho_zero_two_pass_bn_dropout_matches_single_adamw_update():
    import copy
    torch.set_num_threads(2);torch.manual_seed(7)
    net=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.BatchNorm1d(8),torch.nn.GELU(),torch.nn.Dropout(.2),torch.nn.Linear(8,3)).train()
    other=copy.deepcopy(net);x=torch.randn(10,4);y=torch.arange(10)%3
    opt=torch.optim.AdamW(net.parameters(),lr=.001);opt2=torch.optim.AdamW(other.parameters(),lr=.001)
    rng=torch.get_rng_state()
    torch.nn.functional.cross_entropy(net(x),y).backward();opt.step()
    torch.set_rng_state(rng)
    torch.nn.functional.cross_entropy(other(x),y).backward()
    saved=perturb_weights(other.parameters(),0);opt2.zero_grad(set_to_none=True)
    torch.set_rng_state(rng)
    with preserve_bn_buffers(other):
        torch.nn.functional.cross_entropy(other(x),y).backward()
    restore_weights(saved);opt2.step()
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in net.state_dict().items())
