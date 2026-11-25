"""PC-only development check: Pi ONNX runtime vs the repository .pt + ROI reference counts."""
import argparse
import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import infer

REFERENCE=ROOT/'model/runs/counting/yolo11n_roi_final_20261125/records.json'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--reference',type=Path,default=REFERENCE)
    parser.add_argument('--no-refine-roi',action='store_true')
    args=parser.parse_args()
    rows=[]
    for record in json.loads(args.reference.read_text()):
        path=Path(record['image_path'])
        with Image.open(path) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB')
        result=infer.predict(image,args.bundle,count_only=True,detector='yolo11n',refine_roi=not args.no_refine_roi)
        truth=int(re.match(r'\d+',path.parent.name).group())
        rows.append(dict(image=path.name[-24:],gt=truth,reference=record['count'],onnx=result['count'],
                         onnx_baseline=result['baseline_count'],reference_baseline=record['baseline_count']))
        print(rows[-1],flush=True)
    same=sum(r['onnx']==r['reference'] for r in rows)
    print(f"ONNX == reference: {same}/{len(rows)} | ONNX == ground truth: {sum(r['onnx']==r['gt'] for r in rows)}/{len(rows)}"
          f" | reference == ground truth: {sum(r['reference']==r['gt'] for r in rows)}/{len(rows)}")
    print('Development check on PC CPU; the 14 multipill images are not an independent camera test.')


if __name__=='__main__':
    main()
