"""Run on the training PC: add verified DINOv2-S / MobileCLIP2-S0 captured5 recognizers to a Pi bundle."""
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
sys.path.insert(0,str(ROOT/'model/scripts'))
import infer

CHECKPOINT_ROOT=ROOT/'model/runs/recognition/captured5_small_encoders_20261125'
NAMES=('dinov2_small','mobileclip2_s0')


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def export_recognizers(checkpoint_root,bundle,samples,names=NAMES,force=False):
    """Export each recognizer to bundle/<RECOGNIZERS[name]['file']> and verify against PyTorch on `samples`."""
    import onnxruntime as ort
    import torch
    from train_small_encoders_geo import SmallEncoderGeo
    bundle=Path(bundle);reports={};metadata_path=bundle/'metadata.json'
    metadata=json.loads(metadata_path.read_text())
    class Wrapper(torch.nn.Module):
        def __init__(self,model):
            super().__init__();self.model=model
        def forward(self,image,geometry):
            return self.model(image,geometry)
    for name in names:
        target=bundle/infer.RECOGNIZERS[name]['file']
        if target.exists() and not force:
            raise FileExistsError(f'{target} exists; pass force=True/--force to replace it.')
    for name in names:
        recognizer=infer.RECOGNIZERS[name];target=bundle/recognizer['file']
        checkpoint=Path(checkpoint_root)/name/'final.pt'
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state['encoder']!=name or len(state['classes'])!=5 or int(state['image_size'])!=recognizer['size']:
            raise ValueError(f'Checkpoint does not match recognizer {name}')
        if 'classes' in metadata and list(state['classes'])!=list(metadata['classes']) and len(set(metadata['classes']))>1:
            raise ValueError('Checkpoint classes differ from bundle metadata classes')
        model=SmallEncoderGeo(name,5,pretrained=False)
        model.load_state_dict(state['model'],strict=True);model.eval()
        wrapper=Wrapper(model).eval()
        rng=np.random.default_rng(20261125)
        cases=[]
        for sample in samples:
            with Image.open(sample) as raw:image=raw.convert('RGB')
            cases.append((infer.recognition_tensor(image,recognizer['size'],recognizer['interpolation'],recognizer['normalize']),
                          rng.normal(0,.5,(1,6)).astype(np.float32)))
        first=tuple(torch.from_numpy(a) for a in cases[0])
        with torch.inference_mode():
            torch.onnx.export(wrapper,first,str(target),input_names=['image','geometry'],output_names=['output'],
                              opset_version=17,dynamo=False,do_constant_folding=True)
        session=ort.InferenceSession(str(target),providers=['CPUExecutionProvider'])
        worst=0.;same=True
        for image_array,geo in cases:
            with torch.inference_mode():expected=wrapper(torch.from_numpy(image_array),torch.from_numpy(geo)).numpy()
            actual=session.run(None,{'image':image_array,'geometry':geo})[0]
            np.testing.assert_allclose(actual,expected,rtol=1e-3,atol=1e-3)
            worst=max(worst,float(np.max(np.abs(actual-expected))));same&=bool(np.array_equal(actual.argmax(-1),expected.argmax(-1)))
        if not same:raise ValueError(f'Top1 mismatch for {name}')
        reports[name]=dict(shape=list(actual.shape),same_top1=same,max_abs_error=worst,samples=len(cases))
        metadata.setdefault('sha256',{})[recognizer['file']]=sha256(target)
        metadata.setdefault('recognizers',{})[name]=dict(
            file=recognizer['file'],image_size=recognizer['size'],checkpoint=str(Path(checkpoint).relative_to(ROOT)) if ROOT in Path(checkpoint).resolve().parents else str(checkpoint),
            checkpoint_sha256=sha256(checkpoint),epoch=state.get('epoch'),
            parameters=sum(p.numel() for p in model.parameters()),
            preprocessing='pad to square, bicubic 336, ImageNet normalize' if recognizer['normalize'] else 'pad to square, bilinear 256, RGB [0,1]')
        del session,model,wrapper,state
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
    parity_path=bundle/'parity-report.json'
    parity=json.loads(parity_path.read_text()) if parity_path.is_file() else {}
    parity.setdefault('recognizers',{}).update(reports)
    parity_path.write_text(json.dumps(parity,indent=2)+'\n')
    return reports


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--checkpoints',type=Path,default=CHECKPOINT_ROOT)
    parser.add_argument('--samples',type=Path,nargs='+',required=True,help='Cropped single-pill images for parity verification')
    parser.add_argument('--names',nargs='+',choices=NAMES,default=list(NAMES))
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    print(json.dumps(export_recognizers(args.checkpoints,args.bundle,args.samples,args.names,args.force),indent=2))


if __name__=='__main__':
    main()
