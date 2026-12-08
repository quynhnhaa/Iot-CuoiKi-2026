"""Run on the training PC: export an FP32 ONNX bundle and verify real-image parity."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import models

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT/'model/scripts'))
from infer import detector_tensor, recognition_tensor, defect_tensor, geometry, crop_bounds, decode_detections, restore_boxes
import train_recognition_dinov2_scale_v3 as architecture
from infer_yolov7_cpu_safe import load_detector


class DetectorOutput(torch.nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,image):
        return self.model(image)[0]


def export_and_check(model,arrays,names,path):
    import onnx
    import onnxruntime as ort
    tensors=tuple(torch.from_numpy(a) for a in arrays)
    model.eval()
    with torch.inference_mode():
        expected=model(*tensors).numpy()
        # First warm-up initializes YOLO grids before tracing.
        torch.onnx.export(model,tensors,str(path),input_names=names,output_names=['output'],
                          opset_version=17,dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(path))
    options=ort.SessionOptions()
    options.intra_op_num_threads=4
    session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    actual=session.run(None,dict(zip(names,arrays)))[0]
    np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-3)
    metrics=dict(shape=list(actual.shape),max_abs_error=float(np.max(np.abs(actual-expected))),
                 allclose_rtol=1e-3,allclose_atol=1e-3)
    if expected.ndim==2:
        metrics['same_top1']=bool(np.array_equal(expected.argmax(-1),actual.argmax(-1)))
        if not metrics['same_top1']:
            raise ValueError(f'Top1 mismatch: {path}')
    print(path.name,metrics,flush=True)
    del session
    gc.collect()
    return expected,metrics


def checksum(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'model/runs/pi4/captured5_fp32')
    parser.add_argument('--sample',type=Path,required=True,help='One full camera image, used for parity verification')
    parser.add_argument('--dino-hub',type=Path,default=Path(architecture.DINOV2_HUB))
    parser.add_argument('--recognition',choices=['captured5','vaipe11','vaipe50'],default='captured5')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error('Output directory must be empty; choose a new directory to avoid stale bundles.')
    torch.set_num_threads(4)
    with Image.open(args.sample) as raw:
        image=ImageOps.exif_transpose(raw).convert('RGB')
    paths={
        'captured5':'captured_5drugs_dinov2_v1',
        'vaipe11':'dinov2_scale_aware_11class_v3',
        'vaipe50':'dinov2_scale_aware_50class',
    }
    recognition_path=ROOT/'model/runs/recognition'/paths[args.recognition]/'best.pt'
    defect_path=ROOT/'model/runs/defect/efficientnetv2s_captured_v2/best.pt'
    if not (args.dino_hub/'hubconf.py').is_file():
        raise FileNotFoundError(args.dino_hub)
    report={}
    detector=DetectorOutput(load_detector())
    tensor,ratio,pad=detector_tensor(np.asarray(image))
    expected,report['detector']=export_and_check(detector,[tensor],['image'],args.output_dir/'detector.onnx')
    boxes=decode_detections(expected)
    if len(boxes)!=1:
        raise ValueError(f'Parity sample must contain exactly one detection, found {len(boxes)}. Choose another sample and empty output dir.')
    box=restore_boxes(boxes[:,:4],ratio,pad,image.size)[0]
    bounds=crop_bounds(box,image.size)
    crop=image.crop(bounds)
    del detector,expected
    gc.collect()

    saved=torch.load(recognition_path,map_location='cpu',weights_only=False)
    original_load=torch.hub.load
    def local_load(repo,entry,*a,**kw):
        if entry=='dinov2_vitb14':
            return original_load(str(args.dino_hub),entry,source='local',pretrained=False)
        return original_load(repo,entry,*a,**kw)
    with patch.object(torch.hub,'load',side_effect=local_load):
        recognizer=architecture.ScaleAwareDINOv2(num_classes=len(saved['classes']),unfreeze_blocks=0)
    recognizer.load_state_dict(saved['model'],strict=True)
    metadata=dict(format_version=1,recognition_name=args.recognition,classes=saved['classes'],
                  geo_mean=np.asarray(saved['geo_mean']).tolist(),geo_std=np.asarray(saved['geo_std']).tolist(),
                  defect_threshold=.40,defect_classes=['normal','defective'],
                  detector_input=[1,3,640,640],recognition_input=[1,3,336,336],geometry_input=[1,6],
                  defect_input=[1,3,224,224],crop_margin=.08,
                  notes='Closed-set prediction only; no actuator authorization. Defect model adapted on captured data.')
    geo=(geometry(bounds,image.size)-np.array(metadata['geo_mean'],np.float32))/np.maximum(np.array(metadata['geo_std'],np.float32),1e-5)
    _,report['recognition']=export_and_check(recognizer,[recognition_tensor(crop),geo[None]],['image','geometry'],args.output_dir/'recognition.onnx')
    del recognizer,saved
    gc.collect()

    inspector=models.efficientnet_v2_s(weights=None)
    inspector.classifier[1]=torch.nn.Linear(inspector.classifier[1].in_features,2)
    saved=torch.load(defect_path,map_location='cpu',weights_only=False)
    inspector.load_state_dict(saved['model'],strict=True)
    _,report['defect']=export_and_check(inspector,[defect_tensor(crop)],['image'],args.output_dir/'defect.onnx')
    del inspector,saved
    gc.collect()
    metadata['sha256']={p.name:checksum(p) for p in args.output_dir.glob('*.onnx')}
    (args.output_dir/'metadata.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    report['sample']=str(args.sample)
    report['verified_on']='training PC, ONNX Runtime CPU; not Raspberry Pi hardware'
    (args.output_dir/'parity-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Verified bundle:',args.output_dir,flush=True)


if __name__=='__main__':
    main()
