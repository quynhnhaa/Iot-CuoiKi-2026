"""Train/evaluate nano pill detectors sequentially, with immutable manifests.

Full training never uses multipill or held-out test for fitting. Results on the
14 multipill development photos do NOT establish Raspberry Pi deployment quality.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'));sys.path.insert(0,str(ROOT/'model/scripts'))
MODELS=('yolo11n','yolo26n')
SUITE=ROOT/'model/runs/detector/nano_pill_comparison_20261125'
SMOKE=ROOT/'model/runs/detector/nano_pill_smoke_20261125'
SPLITS=ROOT/'data/processed/vaipe/splits'
DATA=ROOT/'data/processed/vaipe/yolov7/pill.yaml'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,data):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def audit_manifests(folder=SPLITS,splits=('train','validation','test')):
    locations={};images=set();result={}
    for split in splits:
        path=Path(folder)/f'{split}.csv';rows=list(csv.DictReader(path.open()))
        for row in rows:
            if row['image_id'] in images:raise ValueError('image leakage/duplicate')
            images.add(row['image_id'])
            group=row['group_id']
            if group in locations and locations[group]!=split:raise ValueError('group leakage')
            locations[group]=split
            if row.get('validation_errors'):raise ValueError('Invalid annotation in split')
        result[split]=dict(images=len(rows),boxes=sum(int(r['box_count']) for r in rows),
                           groups=len({r['group_id'] for r in rows}),sha256=sha(path))
    return result


def training_config(name,epochs=30,batch=8,workers=4):
    if name not in MODELS:raise ValueError('Unknown model')
    return dict(epochs=epochs,imgsz=640,batch=batch,workers=workers,seed=20261125,
        optimizer='AdamW',lr0=.001,lrf=.01,weight_decay=.0005,warmup_epochs=3.,
        deterministic=True,amp=True,patience=0,cache=False,save=True,save_period=-1,
        plots=False,verbose=False,nms=name!='yolo26n',close_mosaic=min(10,max(0,epochs//3)))


def inference_config(name):
    return dict(imgsz=640,batch=8,conf=.001,iou=.45,max_det=300,quantize=None,
                nms=name!='yolo26n',verbose=False,stream=True,save=False)


def smoke_data(suite):
    import yaml
    for split,number in [('train',32),('validation',16)]:
        rows=list(csv.DictReader((SPLITS/f'{split}.csv').open()))[:number]
        paths=[str(ROOT/'data/processed/vaipe/yolov7/images'/split/Path(r['image_path']).name) for r in rows]
        if any(not Path(p).is_file() for p in paths):raise FileNotFoundError('Missing smoke images')
        (suite/f'smoke-{split}.txt').write_text('\n'.join(paths)+'\n')
    path=suite/'smoke-data.yaml'
    path.write_text(yaml.safe_dump(dict(train=str(suite/'smoke-train.txt'),val=str(suite/'smoke-validation.txt'),names={0:'pill'},nc=1)))
    return path


def resume_strategy(checkpoint_epoch,has_optimizer,csv_epochs,target_epochs,best_exists):
    complete=checkpoint_epoch>=target_epochs-1 or (checkpoint_epoch<0 and not has_optimizer and csv_epochs>=target_epochs)
    if complete:
        if not best_exists:raise ValueError('Completed training is missing best.pt')
        return 'validate_completed'
    if checkpoint_epoch>=0 and has_optimizer:return 'resume_training'
    raise ValueError('Incomplete checkpoint has no resumable optimizer; cannot infer completion')


def train_one(name,suite,epochs,batch,workers,smoke=False,resume=False):
    import torch,ultralytics
    from ultralytics import YOLO
    run=suite/name;weights=ROOT/'model/checkpoints'/f'{name}.pt'
    device=0 if torch.cuda.is_available() else 'cpu'
    data=smoke_data(suite) if smoke else DATA
    config=training_config(name,epochs,batch,workers)
    manifest=dict(model=name,training=config,data=str(data),smoke=smoke,
        source_sha256=dict(pretrained=sha(weights),data=sha(data)),split_audit=audit_manifests(),
        torch=torch.__version__,ultralytics=ultralytics.__version__,device=str(device),
        selection='Ultralytics best.pt chosen by validation fitness; test/multipill not used for training')
    if run.exists():
        if not resume:raise FileExistsError(run)
        previous=json.loads((run/'run-manifest.json').read_text())
        for key in ['model','training','data','smoke','source_sha256','split_audit','torch','ultralytics']:
            if previous[key]!=manifest[key]:raise ValueError(f'Resume mismatch: {key}')
    else:
        run.mkdir(parents=True);write_json(run/'run-manifest.json',manifest)
    if (run/'training_done.json').exists():return
    def progress(trainer):
        values={k:float(v) for k,v in (trainer.metrics or {}).items() if isinstance(v,(int,float))}
        write_json(run/'train-progress.json',dict(epoch=trainer.epoch+1,epochs=trainer.epochs,metrics=values))
    last=run/'weights/last.pt'
    model=YOLO(str(last if resume and last.exists() else weights))
    model.add_callback('on_fit_epoch_end',progress)
    start=time.monotonic()
    if resume and last.exists():
        rows=list(csv.DictReader((run/'results.csv').open())) if (run/'results.csv').exists() else []
        csv_epochs=max((int(float(r.get('epoch',0))) for r in rows),default=0)
        strategy=resume_strategy(int(model.ckpt.get('epoch',-1)),model.ckpt.get('optimizer') is not None,
                                 csv_epochs,epochs,(run/'weights/best.pt').exists())
        if strategy=='validate_completed':
            # Ultralytics may already have stripped optimizer before final validation failed.
            best=run/'weights/best.pt'
            recovered=YOLO(str(best))
            recovered.val(data=str(data),imgsz=640,batch=batch,workers=workers,device=device,
                nms=config['nms'],quantize=None,conf=.001,iou=.45,plots=False,verbose=False,
                project=str(run/'recovery_validation'),name='best',exist_ok=True)
            write_json(run/'training_done.json',dict(seconds=None,recovery_validation_seconds=time.monotonic()-start,
                best_sha256=sha(best),smoke=smoke,recovered_after_training=True))
            return
        model.train(resume=True,device=device)
    else:
        model.train(data=str(data),device=device,project=str(suite),name=name,exist_ok=True,**config)
    best=run/'weights/best.pt'
    if not best.is_file():raise FileNotFoundError('Training finished without best.pt')
    write_json(run/'training_done.json',dict(seconds=time.monotonic()-start,best_sha256=sha(best),smoke=smoke))


def predictions(name,run,split,device):
    from ultralytics import YOLO
    part='val' if split=='validation' else 'test'
    path=ROOT/f'data/processed/vaipe/dino_coco/annotations/instances_{part}2017.json'
    gt=json.loads(path.read_text());info={Path(r['file_name']).name:r for r in gt['images']}
    output=run/f'{split}_predictions.json';metadata=run/f'{split}_prediction_meta.json'
    if output.exists() and metadata.exists():return gt,json.loads(output.read_text())
    model=YOLO(str(run/'weights/best.pt'));seen=set();raw=[];speed={}
    for result in model.predict(source=str(ROOT/f'data/processed/vaipe/dino_coco/{part}2017'),device=device,**inference_config(name)):
        filename=Path(result.path).name
        if filename not in info or filename in seen:raise ValueError('Unexpected or duplicate image')
        seen.add(filename);image=info[filename]
        if result.orig_shape!=(image['height'],image['width']):raise ValueError('EXIF orientation mismatch')
        for xyxy,score,cls in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist()):
            if int(cls)!=0:raise ValueError('Unexpected non-pill class')
            x0,y0,x1,y1=xyxy
            raw.append(dict(image_id=image['id'],bbox=[x0,y0,x1-x0,y1-y0],score=score,category_id=0))
        for k,v in result.speed.items():speed[k]=speed.get(k,0.)+v
        if len(seen)%200==0:print(name,split,len(seen),'/',len(info),flush=True)
    if len(seen)!=len(info):raise ValueError('Missing images')
    end2end=bool(getattr(model.predictor.model,'end2end',False))
    if name=='yolo26n' and not end2end:raise ValueError('YOLO26 NMS-free mode not activated')
    write_json(output,raw)
    write_json(metadata,dict(checkpoint_sha256=sha(run/'weights/best.pt'),annotation_sha256=sha(path),
        images=len(seen),inference=inference_config(name),device=str(device),actual_end2end=end2end,
        speed_ms_per_image={k:v/len(seen) for k,v in speed.items()},speed_scope='training machine, NOT Raspberry Pi'))
    return gt,raw


def count_report(gt,raw,confidence):
    from src.common.pill_counting import score_image,summarize
    grouped={r['id']:[] for r in gt['images']};pred={k:[] for k in grouped}
    for a in gt['annotations']:grouped[a['image_id']].append({'bbox':a['bbox']})
    for p in raw:
        if p['score']>=confidence:pred[p['image_id']].append(p)
    records=[score_image(k,grouped[k],pred[k]) for k in grouped]
    return dict(summary=summarize(records),records=records)


def evaluate_one(name,suite):
    import torch
    from pycocotools.coco import COCO
    from compare_pill_detectors_coco import evaluate
    from calibrate_pill_counting import CONFIDENCES,select_configuration
    run=suite/name;device=0 if torch.cuda.is_available() else 'cpu'
    if (run/'evaluation_done.json').exists():return
    gt,raw=predictions(name,run,'validation',device)
    lock=run/'confidence_selection.json'
    if not lock.exists():
        grid=[dict(split='validation',confidence=conf,nms_iou=.45,**count_report(gt,raw,conf)['summary']) for conf in CONFIDENCES]
        chosen=select_configuration(grid)
        write_json(lock,dict(selected=chosen,validation_only=True,grid=grid,checkpoint_sha256=sha(run/'weights/best.pt')))
    selected=json.loads(lock.read_text())['selected']['confidence']
    gt,raw=predictions(name,run,'test',device)
    reports={key:count_report(gt,raw,conf) for key,conf in [('confidence_025',.25),('validation_selected',selected)]}
    for key,value in reports.items():write_json(run/f'test_count_{key}.json',value)
    coco=COCO(str(ROOT/'data/processed/vaipe/dino_coco/annotations/instances_test2017.json'))
    metrics=evaluate(coco,name,run/'test_predictions.json',{})
    camera=evaluate_multipill(name,run,device,selected)
    write_json(run/'evaluation_done.json',dict(model=name,test_count={k:v['summary'] for k,v in reports.items()},
        selected_confidence=selected,coco=metrics,camera_development=camera,
        checkpoint_sha256=sha(run/'weights/best.pt'),pi4_latency=None))


def evaluate_multipill(name,run,device,selected):
    from ultralytics import YOLO
    from evaluate_multipill_counts import folder_count,count_metrics
    from src.common.counting_dust import filter_dust
    source=ROOT/'data/captured/multipill'
    if not source.is_dir():return dict(status='not_available')
    model=YOLO(str(run/'weights/best.pt'));records=[]
    config=inference_config(name);config['batch']=1
    sources=[str(p) for p in sorted(source.rglob('*')) if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}]
    for result in model.predict(source=sources,device=device,**config):
        path=Path(result.path);gt_count=folder_count(path.relative_to(source).parts[0])
        objects=[]
        for xyxy,score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist()):
            x0,y0,x1,y1=xyxy;objects.append(dict(bbox=[x0,y0,x1-x0,y1-y0],score=score))
        base=[p for p in objects if p['score']>=.25]
        dust=filter_dust(base)
        records.append(dict(image_path=str(path),gt_count=gt_count,
            baseline=len(base),selected=sum(p['score']>=selected for p in objects),
            dust=len(dust['detections']),needs_dust_review=dust['needs_review'],detections=objects))
    if not records:raise ValueError('No camera images evaluated')
    results={key:count_metrics([dict(gt_count=r['gt_count'],pred_count=r[key]) for r in records])
             for key in ['baseline','selected','dust']}
    write_json(run/'camera_development.json',dict(status='DEVELOPMENT_not_independent_test',metrics=results,records=records))
    return results


def export_one(name,suite):
    import onnx,onnxruntime as ort
    from ultralytics import YOLO
    run=suite/name
    if (run/'export_done.json').exists():return
    model=YOLO(str(run/'weights/best.pt'))
    exported=Path(model.export(format='onnx',imgsz=640,batch=1,opset=17,dynamic=False,simplify=False,
                               quantize=None,nms=False if name=='yolo26n' else None,device='cpu'))
    onnx.checker.check_model(onnx.load(str(exported)))
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(str(exported),sess_options=options,providers=['CPUExecutionProvider'])
    import numpy as np
    inputs=session.get_inputs();outputs=session.run(None,{inputs[0].name:np.zeros((1,3,640,640),dtype=np.float32)})
    write_json(run/'export_done.json',dict(onnx=str(exported),bytes=exported.stat().st_size,
        input_shape=inputs[0].shape,outputs=[list(x.shape) for x in outputs],
        ort_load_and_forward=True,pi4_latency=None,
        ncnn_status='not_exported_converter_not_installed' if importlib.util.find_spec('pnnx') is None else 'converter_available_not_exported',
        note='ONNX FP32 verified on host only. Measure latency/accuracy on Pi4; model-specific output decoding is required.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--worker',choices=MODELS)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--epochs',type=int,default=30)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();suite=SMOKE if args.smoke else SUITE
    epochs=1 if args.smoke else args.epochs
    if args.worker:
        train_one(args.worker,suite,epochs,args.batch,args.workers,args.smoke,args.resume)
        if args.smoke:
            from ultralytics import YOLO
            import torch
            run=suite/args.worker
            probe=YOLO(str(run/'weights/best.pt'))
            result=list(probe.predict(source=str(suite/'smoke-validation.txt'),
                device=0 if torch.cuda.is_available() else 'cpu',**inference_config(args.worker)))
            actual_end2end=bool(getattr(probe.predictor.model,'end2end',False))
            if args.worker=='yolo26n' and not actual_end2end:raise ValueError('YOLO26 end-to-end smoke failed')
            write_json(run/'smoke_inference.json',dict(images=len(result),end2end=actual_end2end,not_a_quality_benchmark=True))
            del probe
            if torch.cuda.is_available():torch.cuda.empty_cache()
            export_one(args.worker,suite)
        else:
            evaluate_one(args.worker,suite)
            export_one(args.worker,suite)
        return
    if suite.exists() and not args.resume:raise FileExistsError('Suite already exists; use --resume')
    suite.mkdir(parents=True,exist_ok=args.resume)
    status=dict(state='running',smoke=args.smoke,completed=[],current=None)
    suite_config=dict(models=list(MODELS),epochs=epochs,batch=args.batch,workers=args.workers,
        split_audit=audit_manifests(),smoke=args.smoke)
    manifest_path=suite/'suite_manifest.json'
    if args.resume and manifest_path.exists() and json.loads(manifest_path.read_text())!=suite_config:
        raise ValueError('Suite resume configuration mismatch')
    if not manifest_path.exists():write_json(manifest_path,suite_config)
    for name in MODELS:
        status.update(current=name,state='running');write_json(suite/'suite_status.json',status)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',name,'--epochs',str(epochs),
             '--batch',str(args.batch),'--workers',str(args.workers)]
        if args.smoke:cmd.append('--smoke')
        if args.resume:cmd.append('--resume')
        print('START',name,'smoke=',args.smoke,flush=True)
        with (suite/f'{name}.log').open('a' if args.resume else 'w') as log:
            result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(state='failed',error=f'{name} exit={result.returncode}; inspect log')
            write_json(suite/'suite_status.json',status);raise SystemExit(result.returncode)
        status['completed'].append(name);write_json(suite/'suite_status.json',status)
        print('DONE',name,flush=True)
    status.update(state='completed',current=None);write_json(suite/'suite_status.json',status)


if __name__=='__main__':main()
