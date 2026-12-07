import sys
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_mobilenet_vaipe_distillation import distillation_loss, audit_groups, classification_metrics, MobileNetGeo


def test_kd_matches_formula_and_does_not_backprop_teacher():
    student=torch.randn(3,4,requires_grad=True)
    teacher=torch.randn(3,4,requires_grad=True)
    labels=torch.tensor([0,1,2]);temperature=4.
    loss=distillation_loss(student,teacher,labels,alpha=.5,temperature=temperature)
    expected=.5*F.cross_entropy(student,labels)+.5*temperature**2*F.kl_div(F.log_softmax(student/temperature,-1),F.softmax(teacher.detach()/temperature,-1),reduction='batchmean')
    assert torch.allclose(loss,expected)
    loss.backward()
    assert student.grad is not None and teacher.grad is None


def test_zero_alpha_is_ce():
    z=torch.randn(2,3);y=torch.tensor([0,2])
    assert torch.allclose(distillation_loss(z,torch.randn_like(z),y,alpha=0),F.cross_entropy(z,y))


def test_group_audit_rejects_overlap_and_accepts_disjoint():
    audit_groups({'train':[{'group_id':'a'}],'validation':[{'group_id':'b'}]})
    with pytest.raises(ValueError,match='group'):
        audit_groups({'train':[{'group_id':'a'}],'validation':[{'group_id':'a'}]})


def test_metrics_include_absent_predictions():
    metrics=classification_metrics([0,0,1],[0,1,1],[7,46])
    assert metrics['accuracy']==pytest.approx(2/3)
    assert metrics['macro_f1']==pytest.approx(2/3)
    assert metrics['per_class']['7']['recall']==.5


def test_student_two_input_forward_and_reload():
    torch.set_num_threads(2)
    net=MobileNetGeo(3,pretrained=False).eval()
    x=torch.rand(2,3,224,224);g=torch.rand(2,6)
    with torch.no_grad():a=net(x,g)
    other=MobileNetGeo(3,pretrained=False).eval();other.load_state_dict(net.state_dict(),strict=True)
    with torch.no_grad():b=other(x,g)
    assert a.shape==(2,3) and torch.equal(a,b)
    assert sum(p.numel() for p in net.parameters())<6_000_000


def test_cached_teacher_and_student_see_same_augmented_view(tmp_path):
    import numpy as np
    from PIL import Image
    from train_mobilenet_vaipe_distillation import Views
    path=tmp_path/'crop.png'
    Image.fromarray(np.random.default_rng(1).integers(0,256,(120,240,3),dtype=np.uint8)).save(path)
    rows=[dict(crop_path=str(path),class_id='7',img_w='400',img_h='300',
               crop_left='10',crop_top='20',crop_right='250',crop_bottom='140')]
    mean=np.zeros(6,np.float32);std=np.ones(6,np.float32)
    cache=np.array([[[2.]]],np.float32)
    teacher=Views(rows,[7],mean,std,view=0,seed=42)
    student=Views(rows,[7],mean,std,view=0,seed=42,student=True,cache=cache)
    t,g,y,_=teacher[0];x,sg,sy,z=student[0]
    assert torch.equal(x,F.interpolate(t[None],(224,224),mode='bilinear',align_corners=False)[0])
    assert torch.equal(g,sg) and y==sy==0 and float(z[0])==2
    assert torch.equal(teacher[0][0],t)


def test_student_336_preserves_teacher_pixels_and_geometry(tmp_path):
    import numpy as np
    from PIL import Image
    from train_mobilenet_vaipe_distillation import Views
    path=tmp_path/'pill.png'
    Image.fromarray(np.random.default_rng(9).integers(0,256,(97,183,3),dtype=np.uint8)).save(path)
    rows=[dict(crop_path=str(path),class_id='7',img_w='400',img_h='300',crop_left='10',crop_top='20',crop_right='193',crop_bottom='117')]
    mean=np.zeros(6,np.float32);std=np.ones(6,np.float32)
    teacher=Views(rows,[7],mean,std,view=1,seed=42)
    student=Views(rows,[7],mean,std,view=1,seed=42,student=True,student_size=336)
    t,g,y,_=teacher[0];x,sg,sy,_=student[0]
    assert x.shape==(3,336,336) and torch.equal(x,t)
    assert torch.equal(g,sg) and y==sy
