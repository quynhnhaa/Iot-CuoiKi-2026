"""Camera/video loop with frame-difference gating: run the pipeline only after the scene changes and settles."""
import argparse
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import infer
import infer_ncnn

SMALL=(160,120)
MAX_SHIFT=8


class MotionGate:
    """Decides per frame whether to run the pipeline. update() returns None, 'first', 'changed' or 'refresh'.

    Frames are compared at 160x120 after estimating and undoing a small global camera shift (phase
    correlation, up to MAX_SHIFT small pixels) and the median brightness shift. A pixel counts as changed
    when its grey level still differs by more than pixel_threshold. The scene is "still" once the frames
    stay within settle_fraction of the frame that started the still period for settle_frames and
    settle_seconds. A still scene triggers when more than change_fraction of pixels differ from the last
    processed frame, or every refresh_seconds (0 disables).
    """
    def __init__(self,pixel_threshold=25,change_fraction=.001,settle_fraction=.001,settle_frames=5,refresh_seconds=30.,settle_seconds=.5):
        if not 0<pixel_threshold<255:
            raise ValueError('pixel_threshold must be between 0 and 255')
        if not 0<change_fraction<=1 or not 0<=settle_fraction<=1:
            raise ValueError('change_fraction in (0, 1] and settle_fraction in [0, 1] required')
        if settle_frames<1 or settle_seconds<0 or refresh_seconds<0:
            raise ValueError('settle_frames >= 1, settle_seconds >= 0 and refresh_seconds >= 0 required')
        self.pixel_threshold=pixel_threshold
        self.change_fraction=change_fraction
        self.settle_fraction=settle_fraction
        self.settle_frames=settle_frames
        self.settle_seconds=settle_seconds
        self.refresh_seconds=refresh_seconds
        self.anchor=None
        self.still_since=None
        self.last_changed_fraction=0.
        self.forget()

    def forget(self):
        """Drop the processed reference so the current scene is run again once still."""
        self.reference=None
        self.reference_time=None
        self.still=0

    def changed_fraction(self,current,other):
        """Fraction of pixels of `current` that differ from `other`, with and without undoing a global shift."""
        def differs(b):
            diff=current.astype(np.int16)-b.astype(np.int16)
            diff-=int(np.median(diff))
            return np.abs(diff)>self.pixel_threshold
        fraction=float(differs(other).mean())
        if fraction:
            (dx,dy),_=cv2.phaseCorrelate(other.astype(np.float32),current.astype(np.float32))
            if max(abs(dx),abs(dy))<=MAX_SHIFT:
                height,width=other.shape
                moved=cv2.warpAffine(other,np.float32([[1,0,dx],[0,1,dy]]),(width,height),borderMode=cv2.BORDER_REPLICATE)
                mx,my=int(np.ceil(abs(dx))),int(np.ceil(abs(dy)))
                fraction=min(fraction,float(differs(moved)[my:height-my,mx:width-mx].mean()))
        return fraction

    def update(self,bgr,now):
        gray=cv2.cvtColor(cv2.resize(bgr,SMALL,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        gray=cv2.GaussianBlur(gray,(3,3),0)
        if self.anchor is None or self.changed_fraction(gray,self.anchor)>self.settle_fraction:
            self.anchor=gray
            self.still_since=now
            self.still=0
            return None
        self.still+=1
        if self.still<self.settle_frames or now-self.still_since<self.settle_seconds-1e-6:
            return None
        if self.reference is None:
            reason='first'
        else:
            self.last_changed_fraction=self.changed_fraction(gray,self.reference)
            if self.last_changed_fraction>self.change_fraction:
                reason='changed'
            elif self.refresh_seconds and now-self.reference_time>=self.refresh_seconds:
                reason='refresh'
            else:
                return None
        self.reference=gray
        self.reference_time=now
        return reason


def latest_frames(capture):
    """Live camera: a reader thread keeps only the newest frame, so slow inference never builds a backlog."""
    state=dict(frame=None,index=-1,time=0.,done=False)
    condition=threading.Condition()
    stop=threading.Event()
    def reader():
        index=0
        try:
            while not stop.is_set():
                ok,frame=capture.read()
                if not ok:
                    break
                with condition:
                    state.update(frame=frame,index=index,time=time.monotonic())
                    condition.notify()
                index+=1
        finally:
            with condition:
                state['done']=True
                condition.notify()
    thread=threading.Thread(target=reader,daemon=True)
    thread.start()
    last=-1
    try:
        while True:
            with condition:
                condition.wait_for(lambda:state['index']>last or state['done'])
                if state['index']<=last:
                    return
                last,stamp,frame=state['index'],state['time'],state['frame']
            yield last,stamp,frame
    finally:
        stop.set()
        thread.join(timeout=2)
        capture.release()


def read_frames(source):
    """Yield (frame_index, seconds, bgr). A number is a live camera; anything else is a video file/URL."""
    live=str(source).isdigit()
    capture=cv2.VideoCapture(int(source) if live else str(source))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f'Cannot open source: {source}')
    if live or '://' in str(source):
        yield from latest_frames(capture)
        return
    fps=capture.get(cv2.CAP_PROP_FPS) or 30.
    index=0
    try:
        while True:
            ok,frame=capture.read()
            if not ok:
                break
            yield index,index/fps,frame
            index+=1
    finally:
        capture.release()
    if not index:
        raise RuntimeError(f'No frames in source: {source}')


def run(frames,predictor,gate,output_dir,save_images=True,max_frames=0,report=None):
    """Process frames; write events.jsonl plus frame_<index>.json/.jpg for every pipeline run. gate=None runs all."""
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    stats=dict(frames=0,inferences=0,errors=0)
    with (output_dir/'events.jsonl').open('w') as events:
        for index,stamp,frame in frames:
            stats['frames']+=1
            reason='every_frame' if gate is None else gate.update(frame,stamp)
            if reason:
                stats['inferences']+=1
                image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                try:
                    result=predictor.predict(image)
                except Exception as error:
                    # A failed run must never look like zero pills, and the scene is tried again.
                    stats['errors']+=1
                    result=dict(scene_status='ERROR',count=None,error=str(error))
                    if gate is not None:
                        gate.forget()
                result.update(frame=index,seconds=round(stamp,3),trigger=reason)
                name=f'frame_{index:06d}'
                (output_dir/f'{name}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
                if save_images and result['scene_status']!='ERROR':
                    if not cv2.imwrite(str(output_dir/f'{name}.jpg'),infer.annotate(image,result)):
                        raise OSError(f'Cannot write {name}.jpg')
                row={key:result.get(key) for key in ('frame','seconds','trigger','count','scene_status','class_counts','error')}
                line=json.dumps(row,ensure_ascii=False)
                events.write(line+'\n')
                events.flush()
                if report:
                    report(line)
            if max_frames and stats['frames']>=max_frames:
                break
    return stats


def main():
    infer_ncnn.use_ncnn()
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,help='Camera number (0) or video file')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=here/'runtime-config.json')
    parser.add_argument('--bundle',type=Path,default=here/'bundle')
    parser.add_argument('--recognizer',choices=tuple(infer.RECOGNIZERS))
    parser.add_argument('--defect-model',choices=tuple(infer.DEFECTS))
    parser.add_argument('--count-only',action='store_true')
    parser.add_argument('--no-gate',action='store_true',help='Run the pipeline on every frame')
    parser.add_argument('--pixel-threshold',type=int,default=25)
    parser.add_argument('--change-fraction',type=float,default=.001)
    parser.add_argument('--settle-fraction',type=float,default=.001)
    parser.add_argument('--settle-frames',type=int,default=5)
    parser.add_argument('--settle-seconds',type=float,default=.5,help='The scene must also stay still this long')
    parser.add_argument('--refresh-seconds',type=float,default=30.,help='Re-run a still scene this often; 0 disables')
    parser.add_argument('--no-annotated',action='store_true')
    parser.add_argument('--max-frames',type=int,default=0,help='Stop after this many frames; 0 = no limit')
    args=parser.parse_args()
    config=infer.load_runtime_config(args.config)
    if args.recognizer:
        config['recognizer']=args.recognizer
    if args.defect_model:
        config['defect_model']=args.defect_model
    if args.count_only:
        config['count_only']=True
    try:
        gate=None if args.no_gate else MotionGate(args.pixel_threshold,args.change_fraction,args.settle_fraction,
                                                  args.settle_frames,args.refresh_seconds,
                                                  args.settle_seconds)
    except ValueError as error:
        parser.error(str(error))
    predictor=infer.Predictor(args.bundle,**config)
    stats=None
    try:
        stats=run(read_frames(args.source),predictor,gate,args.output_dir,not args.no_annotated,args.max_frames,
                  report=lambda line:print(line,flush=True))
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        print(json.dumps(dict(scene_status='ERROR',error=str(error))),flush=True)
        return 1
    finally:
        predictor.close()
    if stats:
        print(json.dumps(stats),flush=True)
    return 1 if stats and stats['errors'] else 0


if __name__=='__main__':
    raise SystemExit(main())
