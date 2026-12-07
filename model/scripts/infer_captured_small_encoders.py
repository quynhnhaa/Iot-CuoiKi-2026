"""Reusable image/frame/video inference for the two captured5 encoder notebooks.
Recognition per retained YOLO box; no defect classifier, tracking or actuator.
"""
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from train_small_encoders_geo import SmallEncoderGeo
from train_captured_small_encoders import CapturedDataset
import train_mobilenet_vaipe_distillation as base


def crop_with_geometry(rgb,bbox,margin=.08):
    if margin<0:raise ValueError('margin must be nonnegative')
    h,w=rgb.shape[:2];x,y,bw,bh=map(float,bbox)
    if bw<=0 or bh<=0:raise ValueError('bbox must have positive area')
    pad=margin*max(bw,bh)
    cl=max(0,min(w,int(x-pad)));ct=max(0,min(h,int(y-pad)))
    cr=max(0,min(w,int(x+bw+pad)));cb=max(0,min(h,int(y+bh+pad)))
    if cr<=cl or cb<=ct:raise ValueError('bbox outside image')
    row=dict(img_w=w,img_h=h,crop_left=cl,crop_top=ct,crop_right=cr,crop_bottom=cb)
    return Image.fromarray(rgb[ct:cb,cl:cr]),[cl,ct,cr,cb],base.architecture.extract_geo_features(row)


def class_counts(objects,classes):
    counts={str(label):0 for label in classes}
    for obj in objects:counts[obj['label']]+=1
    return counts


def read_video_frame(path,index=0):
    if not isinstance(index,int) or index<0:raise ValueError('frame index must be nonnegative integer')
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open video: {path}')
        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
        if not ok:raise ValueError(f'Cannot read frame {index}: {path}')
        return frame
    finally:cap.release()


class CapturedPipeline:
    def __init__(self,encoder,checkpoint,device='auto',confidence=.25,nms_iou=.45,margin=.08,threads=4):
        if not 0<=confidence<=1 or not 0<=nms_iou<=1:raise ValueError('Invalid detection thresholds')
        torch.set_num_threads(threads)
        self.device=torch.device('cuda' if device=='auto' and torch.cuda.is_available() else 'cpu' if device=='auto' else device)
        if self.device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable, select cpu')
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if state.get('encoder')!=encoder or len(state['classes'])!=5:raise ValueError('Checkpoint encoder/classes mismatch')
        self.model=SmallEncoderGeo(encoder,5,pretrained=False)
        self.model.load_state_dict(state['model'],strict=True);self.model.to(self.device).eval()
        self.classes=state['classes'];self.encoder=encoder
        self.mean=np.asarray(state['geo_mean'],np.float32);self.std=np.maximum(np.asarray(state['geo_std'],np.float32),1e-5)
        self.transform=CapturedDataset([],self.mean,self.std,encoder,train=False).transform
        self.confidence=confidence;self.nms_iou=nms_iou;self.margin=margin
        from infer_yolov7_cpu_safe import load_detector,letterbox,non_max_suppression,scale_coords
        self.detector=load_detector();self.letterbox=letterbox;self.nms=non_max_suppression;self.scale_coords=scale_coords
        self.checkpoint=str(Path(checkpoint).resolve())
    @torch.inference_mode()
    def predict_frame(self,frame_bgr):
        if not isinstance(frame_bgr,np.ndarray) or frame_bgr.dtype!=np.uint8 or frame_bgr.ndim!=3 or frame_bgr.shape[2]!=3:
            raise ValueError('Expected uint8 BGR frame HxWx3')
        if min(frame_bgr.shape[:2])<1:raise ValueError('Empty frame')
        started=time.perf_counter();rgb=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2RGB)
        resized=self.letterbox(rgb,640,stride=int(self.detector.stride.max()))[0]
        tensor=torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).float()[None]/255
        prediction=self.detector(tensor)[0]
        boxes=self.nms(prediction,self.confidence,self.nms_iou)[0]
        if len(boxes):boxes[:,:4]=self.scale_coords(tensor.shape[2:],boxes[:,:4],rgb.shape).round()
        detected=time.perf_counter();objects=[];annotated=frame_bgr.copy()
        for i,(x0,y0,x1,y1,score,_) in enumerate(boxes.tolist(),1):
            bbox=[x0,y0,x1-x0,y1-y0]
            crop,crop_box,geo=crop_with_geometry(rgb,bbox,self.margin)
            image=self.transform(crop)[None].to(self.device)
            geo=torch.from_numpy(((geo-self.mean)/self.std).astype(np.float32))[None].to(self.device)
            with torch.autocast('cuda',dtype=torch.bfloat16 if self.device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16,enabled=self.device.type=='cuda'):
                logits=self.model(image,geo)
            probs=logits.float().softmax(-1)[0].cpu().numpy();index=int(probs.argmax());label=self.classes[index]
            objects.append(dict(object_id=i,bbox_xywh=bbox,crop_xyxy=crop_box,detection_confidence=score,label=label,
                confidence=float(probs[index]),probabilities={c:float(p) for c,p in zip(self.classes,probs)}))
            cv2.rectangle(annotated,(int(x0),int(y0)),(int(x1),int(y1)),(30,210,30),2)
            text=f'{i}: {label} {probs[index]:.1%}'
            cv2.putText(annotated,text,(max(0,int(x0)),max(18,int(y0)-7)),cv2.FONT_HERSHEY_SIMPLEX,.55,(20,220,20),2,cv2.LINE_AA)
        counts=class_counts(objects,self.classes)
        cv2.putText(annotated,f'Count: {len(objects)}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.8,(30,210,255),2,cv2.LINE_AA)
        result=dict(encoder=self.encoder,checkpoint=self.checkpoint,count=len(objects),class_counts=counts,objects=objects,
            timing_ms=dict(detector=(detected-started)*1000,recognition_and_draw=(time.perf_counter()-detected)*1000,total=(time.perf_counter()-started)*1000))
        return result,annotated


def process_video(pipeline,path,output_video,output_jsonl,stride=3,max_processed=100):
    if not isinstance(stride,int) or stride<1:raise ValueError('stride must be positive integer')
    if max_processed is not None and (not isinstance(max_processed,int) or max_processed<1):raise ValueError('max_processed must be positive or None')
    path=Path(path).resolve();output_video=Path(output_video).resolve();output_jsonl=Path(output_jsonl).resolve()
    if len({path,output_video,output_jsonl})!=3:raise ValueError('Input/video/JSONL paths must differ')
    output_video.parent.mkdir(parents=True,exist_ok=True);output_jsonl.parent.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(path));writer=None;processed=0;index=0
    try:
        if not cap.isOpened():raise ValueError(f'Cannot open video: {path}')
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0:raise ValueError('Video FPS missing/invalid; cannot preserve timing')
        with output_jsonl.open('w') as log:
            while max_processed is None or processed<max_processed:
                ok,frame=cap.read()
                if not ok:break
                if index%stride==0:
                    result,annotated=pipeline.predict_frame(frame)
                    if writer is None:
                        h,w=annotated.shape[:2]
                        writer=cv2.VideoWriter(str(output_video),cv2.VideoWriter_fourcc(*'mp4v'),fps/stride,(w,h))
                        if not writer.isOpened():raise RuntimeError('Cannot create mp4v writer')
                    writer.write(annotated);result.update(frame_index=index,timestamp_seconds=index/fps)
                    log.write(json.dumps(result,ensure_ascii=False)+'\n');processed+=1
                index+=1
        if not processed:raise ValueError('Video has no readable frames')
        return dict(processed_frames=processed,source_frames_read=index,source_fps=fps,output_fps=fps/stride,
            output_video=str(output_video),output_jsonl=str(output_jsonl),note='Counts per frame; no tracking or unique-pill total across video')
    finally:
        cap.release()
        if writer is not None:writer.release()
