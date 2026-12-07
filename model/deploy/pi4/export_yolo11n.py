"""Run on the training PC: add a verified FP32 YOLO11n detector ONNX to an existing Pi bundle."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
from infer import detector_tensor

DEFAULT_WEIGHTS=ROOT/'model/runs/detector/nano_pill_comparison_20261125/yolo11n/weights/best.pt'
ONNX_NAME='detector_yolo11n.onnx'


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def export_yolo11n(weights,bundle,sample,force=False):
    """Export `weights` to bundle/detector_yolo11n.onnx and verify against PyTorch on `sample`."""
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO
    bundle=Path(bundle);target=bundle/ONNX_NAME
    if target.exists() and not force:
        raise FileExistsError(f'{target} exists; pass force=True/--force to replace it.')
    with Image.open(sample) as raw:
        image=ImageOps.exif_transpose(raw).convert('RGB')
    tensor,_,_=detector_tensor(np.asarray(image))
    with tempfile.TemporaryDirectory() as work:
        # Export from a copy so the training run folder is never modified.
        local=Path(work)/'yolo11n.pt';shutil.copy(weights,local)
        model=YOLO(str(local))
        exported=Path(model.export(format='onnx',imgsz=640,opset=17,simplify=False,dynamic=False,
                                   nms=False,half=False,batch=1))
        shutil.copy(exported,target)
        torch_model=YOLO(str(local)).model.eval().fuse()
        with torch.inference_mode():
            expected=torch_model(torch.from_numpy(tensor))[0].numpy()
    session=ort.InferenceSession(str(target),providers=['CPUExecutionProvider'])
    actual=session.run(None,{session.get_inputs()[0].name:tensor})[0]
    np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-2)
    report=dict(shape=list(actual.shape),input_name=session.get_inputs()[0].name,
                max_abs_error=float(np.max(np.abs(actual-expected))),sample=str(sample),
                weights=str(weights),weights_sha256=sha256(weights),
                verified_on='training PC, ONNX Runtime CPU; not Raspberry Pi hardware')
    metadata_path=bundle/'metadata.json'
    metadata=json.loads(metadata_path.read_text())
    metadata.setdefault('sha256',{})[ONNX_NAME]=sha256(target)
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    parity_path=bundle/'parity-report.json'
    parity=json.loads(parity_path.read_text()) if parity_path.is_file() else {}
    parity['yolo11n']=report
    parity_path.write_text(json.dumps(parity,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--sample',type=Path,required=True,help='One full camera image for parity verification')
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    print(json.dumps(export_yolo11n(args.weights,args.bundle,args.sample,args.force),indent=2))


if __name__=='__main__':
    main()
