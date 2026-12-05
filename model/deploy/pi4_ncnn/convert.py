"""Run on the training PC: convert one model to NCNN (FP32) with pnnx/Ultralytics.

Usage: convert.py yolo11n|effnet_b2|effnet_v2s|dinov2_small|convnext_femto|convnext_nano
Output lands in model/runs/pi4/ncnn-spike/work/<name>/; copy its .ncnn.param/.ncnn.bin into bundle/
as detector_yolo11n, defect_effnet_b2, defect (V2-S) or recognition_<name>. Needs ncnn==1.0.20261020, pnnx.
"""
import sys,os,shutil,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'model/deploy/pi4'),str(ROOT/'model/scripts'),str(ROOT/'model')]
import numpy as np,torch,pnnx
W=ROOT/'model/runs/pi4/ncnn-spike'
(W/'ref-onnx').mkdir(parents=True,exist_ok=True)
which=sys.argv[1]
d=W/'work'/which; d.mkdir(parents=True,exist_ok=True); os.chdir(d)
if which=='yolo11n':
    from ultralytics import YOLO
    import export_yolo11n as e
    shutil.copy(e.DEFAULT_WEIGHTS,d/'yolo11n.pt')
    print(YOLO(str(d/'yolo11n.pt')).export(format='ncnn',imgsz=640,half=False,batch=1))
else:
    if which=='effnet_v2s':
        from torchvision import models
        st=torch.load(ROOT/'model/runs/defect/efficientnetv2s_captured_v2/best.pt',map_location='cpu',weights_only=False)
        m=models.efficientnet_v2_s(weights=None); m.classifier[1]=torch.nn.Linear(m.classifier[1].in_features,2)
        m.load_state_dict(st['model']); inputs=(torch.rand(1,3,224,224),)
    elif which=='effnet_b2':
        from torchvision import models
        import export_defect_b2 as e
        st=torch.load(e.CHECKPOINT,map_location='cpu',weights_only=False)
        m=models.efficientnet_b2(weights=None); m.classifier[1]=torch.nn.Linear(m.classifier[1].in_features,2)
        m.load_state_dict(st['model']); inputs=(torch.rand(1,3,256,256),)
    elif which.startswith('convnext'):
        from train_lightweight_encoders_geo import LightweightEncoderGeo
        run={'convnext_femto':'captured5_convnext_femto_288_lr1e4_20261203','convnext_nano':'rec_v2_convnext_nano_288_cap5_20261204'}[which]
        st=torch.load(ROOT/'model/runs/recognition'/run/which/'final.pt',map_location='cpu',weights_only=False)
        s=int(st['image_size']); assert s==288 and len(st['classes'])==5
        m=LightweightEncoderGeo(which,5,pretrained=False,image_size=s); m.load_state_dict(st['model']); m.eval()
        inputs=(torch.rand(1,3,s,s),torch.rand(1,6))
        torch.onnx.export(m,inputs,str(W/'ref-onnx'/f'recognition_{which}.onnx'),input_names=['image','geometry'],output_names=['output'],opset_version=17,dynamo=False)
        torch.save(m,d/'full.pt')
    else:
        import export_recognizers as e
        from train_small_encoders_geo import SmallEncoderGeo
        st=torch.load(e.CHECKPOINT_ROOT/which/'final.pt',map_location='cpu',weights_only=False)
        m=SmallEncoderGeo(which,5,pretrained=False); m.load_state_dict(st['model'])
        s=int(st['image_size']); inputs=(torch.rand(1,3,s,s),torch.rand(1,6))
    m.eval()
    pnnx.export(m,str(d/'model.pt'),inputs,fp16=False)
