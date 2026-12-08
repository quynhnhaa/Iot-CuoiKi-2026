"""Run on the training PC: add the verified EfficientNet-B2 defect classifier to a Pi bundle."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import infer

CHECKPOINT=ROOT/'model/runs/defect/effb2_aug_nb25_s2_20261125/final.pt'
NAME='effnet_b2'


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def softmax(x):
    e=np.exp(x-x.max(-1,keepdims=True));return e/e.sum(-1,keepdims=True)


def export_defect_b2(checkpoint,bundle,samples,force=False):
    """Export bundle/defect_effnet_b2.onnx and verify logits and NORMAL/DEFECTIVE label against PyTorch."""
    import onnxruntime as ort
    import torch
    from torchvision import models
    bundle=Path(bundle);spec=infer.DEFECTS[NAME];target=bundle/spec['file']
    if target.exists() and not force:
        raise FileExistsError(f'{target} exists; pass force=True/--force to replace it.')
    metadata_path=bundle/'metadata.json'
    metadata=json.loads(metadata_path.read_text())
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=models.efficientnet_b2(weights=None)
    model.classifier[1]=torch.nn.Linear(model.classifier[1].in_features,2)
    model.load_state_dict(state['model'],strict=True);model.eval()
    cases=[]
    for sample in samples:
        with Image.open(sample) as raw:image=raw.convert('RGB')
        cases.append(infer.defect_tensor(image,spec['size']))
    if not cases:raise ValueError('At least one sample crop is required')
    with torch.inference_mode():
        torch.onnx.export(model,(torch.from_numpy(cases[0]),),str(target),input_names=['image'],output_names=['output'],
                          opset_version=17,dynamo=False,do_constant_folding=True)
    session=ort.InferenceSession(str(target),providers=['CPUExecutionProvider'])
    threshold=float(metadata.get('defect_threshold',.4));worst=0.;same=True
    for array in cases:
        with torch.inference_mode():expected=model(torch.from_numpy(array)).numpy()
        actual=session.run(None,{'image':array})[0]
        np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-3)
        worst=max(worst,float(np.max(np.abs(actual-expected))))
        same&=bool((softmax(actual)[0,1]>=threshold)==(softmax(expected)[0,1]>=threshold))
    if not same:raise ValueError('Defect label mismatch between ONNX and PyTorch')
    report=dict(shape=list(actual.shape),same_label=same,max_abs_error=worst,samples=len(cases))
    metadata.setdefault('sha256',{})[spec['file']]=sha256(target)
    metadata.setdefault('defect_models',{})[NAME]=dict(
        file=spec['file'],image_size=spec['size'],threshold=threshold,architecture='efficientnet_b2',
        checkpoint=str(Path(checkpoint).relative_to(ROOT)) if ROOT in Path(checkpoint).resolve().parents else str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),parameters=sum(p.numel() for p in model.parameters()),
        preprocessing='resize straight to 256x256 bilinear, ImageNet normalize')
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    parity_path=bundle/'parity-report.json'
    parity=json.loads(parity_path.read_text()) if parity_path.is_file() else {}
    parity.setdefault('defect_models',{})[NAME]=report
    parity_path.write_text(json.dumps(parity,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    parser.add_argument('--samples',type=Path,nargs='+',required=True,help='Cropped single-pill images for parity verification')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    print(json.dumps(export_defect_b2(args.checkpoint,args.bundle,args.samples,args.force),indent=2))


if __name__=='__main__':
    main()
