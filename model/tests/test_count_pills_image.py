import sys
from pathlib import Path
import torch
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import count_pills_image as counting


def test_counting_rescales_inference_tensors_and_keeps_both_fragments(tmp_path,monkeypatch):
    path=tmp_path/'objects.png'
    Image.new('RGB',(64,64),'white').save(path)
    class Model:
        stride=torch.tensor([32])
        def __call__(self,tensor):return (torch.zeros(1,1,6),)
    def nms(*args):
        # Tensor created during inference mode reproduces PyTorch inplace guard.
        return [torch.tensor([[50.,50.,200.,200.,.9,0.],[300.,300.,450.,450.,.8,0.]])]
    monkeypatch.setattr(counting,'non_max_suppression',nms)
    result,_=counting.detect_image(Model(),path,torch.device('cpu'))
    assert result['count']==2
    assert result['detections'][0]['bbox']==[5.,5.,15.,15.]
