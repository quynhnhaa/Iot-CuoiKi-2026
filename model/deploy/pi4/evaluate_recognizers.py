"""PC-only development check: run the Pi pipeline with each recognizer on the 30 historical captured5 frames.

The frames were used to fine-tune the captured5 models, so this is a regression check, not independent accuracy.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from PIL import Image, ImageOps

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import infer

MANIFEST=ROOT/'model/runs/recognition/captured5_small_encoders_20261125/historical_roi_manifest.json'
FRAMES=ROOT/'data/captured/test/extracted_frames'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--recognizers',nargs='+',default=list(infer.RECOGNIZERS),choices=list(infer.RECOGNIZERS))
    parser.add_argument('--detector',choices=infer.DETECTORS,default='yolo11n')
    args=parser.parse_args()
    rows=json.loads(MANIFEST.read_text())['rows']
    for name in args.recognizers:
        correct=0;counts_ok=0;wrong=[];seconds=0.
        for row in rows:
            with Image.open(FRAMES/row['frame']) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
            started=time.perf_counter()
            result=infer.predict(image,args.bundle,detector=args.detector,recognizer=name,defect=False)
            seconds+=time.perf_counter()-started
            labels=[o['recognition']['label'] for o in result['objects']]
            counts_ok+=result['count']==row['num_boxes']
            if labels==[row['drug_name']]*len(labels) and labels:correct+=1
            else:wrong.append((row['frame'],row['drug_name'],labels))
        print(f"{name}: {correct}/{len(rows)} frames with every object labelled correctly | box count == expected: {counts_ok}/{len(rows)}"
              f" | avg {1000*seconds/len(rows):.0f} ms/frame (PC CPU, includes model load; not Pi)")
        for item in wrong:print('  wrong:',item)


if __name__=='__main__':
    main()
