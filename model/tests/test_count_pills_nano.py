import importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
import torch

SPEC=importlib.util.spec_from_file_location('count_pills_nano',Path(__file__).resolve().parents[1]/'scripts/count_pills_nano.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)

class Boxes:
    xyxy=torch.tensor([[1,2,11,22],[20,10,30,20]],dtype=torch.float)
    conf=torch.tensor([.9,.1])
class Result:boxes=Boxes()
class Model:
    def __init__(self):self.calls=[]
    def predict(self,**kwargs):self.calls.append(kwargs);return [Result()]


def test_adapter_maps_boxes_and_does_not_count_weak_candidates(tmp_path):
    path=tmp_path/'image.png';Image.new('RGB',(100,80),(255,0,0)).save(path)
    model=Model();record,image=m.count_image(model,path)
    assert record['count']==record['baseline_count']==1
    assert record['detections'][0]['bbox']==[1,2,10,20]
    assert record['roi']['roi_calls']==0 and len(model.calls)==1
    assert model.calls[0]['source'][0,0].tolist()==[0,0,255]
    assert record['image_size']==[100,80]


def test_adapter_applies_exif_orientation(tmp_path):
    path=tmp_path/'rotated.jpg';im=Image.new('RGB',(100,80));exif=im.getexif();exif[274]=6;im.save(path,exif=exif)
    model=Model();record,_=m.count_image(model,path)
    assert record['image_size']==[80,100]
    assert model.calls[0]['source'].shape[:2]==(100,80)
