"""EXPERIMENTAL: the Pi 4 pipeline of infer.py with NCNN instead of ONNX Runtime (default 3 models + ConvNeXt recognizers + defect cascade)."""
import functools
import inspect
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

import infer

# Extra recognizers shipped only with the NCNN trial package (same classes, geometry stats and
# preprocessing as DINOv2-S, at 288 px). infer.py itself is unchanged.
for _name in ('convnext_femto','convnext_nano'):
    infer.RECOGNIZERS[_name]=dict(file=f'recognition_{_name}.onnx',size=288,
                                  interpolation=Image.Resampling.BICUBIC,normalize=True)


# Two-stage defect check, shipped only with this package: EfficientNet-B2 first; pills with
# p1 >= CASCADE_GATE are re-checked by EfficientNetV2-S and are DEFECTIVE if (p1+p2)/2 >= CASCADE_THRESHOLD.
CASCADE='cascade_b2_v2s'
CASCADE_GATE=.25
CASCADE_THRESHOLD=.45
infer.DEFECTS[CASCADE]=dict(infer.DEFECTS['effnet_b2'])  # stage 1; stage 2 is added below

_predict=infer.predict
_signature=inspect.signature(_predict)


@functools.wraps(_predict)  # keep infer.predict's signature visible to inspect (and callers)
def predict(*args,**kwargs):
    """infer.predict plus the cascade defect option; other options pass straight through."""
    bound=_signature.bind(*args,**kwargs);bound.apply_defaults();options=bound.arguments
    if options['defect_model']!=CASCADE:
        return _predict(*args,**kwargs)
    started=time.perf_counter()
    result=_predict(*bound.args,**bound.kwargs)
    if options['count_only'] or not options['defect'] or not result['objects']:
        return result
    doubtful=[i for i,obj in enumerate(result['objects']) if obj['defect']['p_defect']>=CASCADE_GATE]
    for obj in result['objects']:
        p1=obj['defect']['p_defect']
        obj['defect'].update(status='NORMAL',p_stage1=p1,p_stage2=None)
    timing=dict(load_ms=0.,inference_ms=0.)
    if doubtful:
        second=infer.DEFECTS['effnet_v2s']
        crops=infer.defect_crops(options['image'].convert('RGB'),result['detections'],options['defect_crop_mode'])
        feeds=({'image':infer.defect_tensor(crops[i],second['size'])} for i in doubtful)
        logits,timing=infer.run_session_many(Path(options['bundle'])/second['file'],feeds,options['threads'],options['cache'])
        for index,output in zip(doubtful,logits):
            defect=result['objects'][index]['defect']
            p2=float(infer.softmax(output)[1]);mean=(defect['p_stage1']+p2)/2
            defect.update(p_defect=mean,p_stage2=p2,status='DEFECTIVE' if mean>=CASCADE_THRESHOLD else 'NORMAL')
    result['timing_ms']['defect_stage2']=timing
    result['defect_cascade']=dict(gate=CASCADE_GATE,threshold=CASCADE_THRESHOLD,stage2_calls=len(doubtful))
    result['timing_ms']['total_ms']=(time.perf_counter()-started)*1000
    return result


infer.predict=predict


class NcnnSession:
    """One NCNN CPU net behind the same run(feed) interface as infer.OnnxSession.

    `path` is the ONNX name infer.py asks for; <stem>.ncnn.param/.bin next to it are loaded.
    NCNN_FP16=1 turns on NCNN's FP16 paths (default off: FP32, closest to the ONNX bundle).
    """
    def __init__(self,path,threads):
        import ncnn
        path=Path(path)
        param=path.with_name(path.stem+'.ncnn.param');weights=path.with_name(path.stem+'.ncnn.bin')
        for file in (param,weights):
            if not file.is_file():
                raise FileNotFoundError(f'Missing NCNN model file: {file.name} (expected at {file})')
        self.ncnn=ncnn
        self.net=ncnn.Net()
        fp16=os.environ.get('NCNN_FP16')=='1'
        self.net.opt.use_vulkan_compute=False
        self.net.opt.num_threads=threads
        self.net.opt.use_fp16_packed=fp16
        self.net.opt.use_fp16_storage=fp16
        self.net.opt.use_fp16_arithmetic=fp16
        self.net.opt.use_bf16_storage=False
        if self.net.load_param(str(param)) or self.net.load_model(str(weights)):
            raise RuntimeError(f'NCNN cannot load {param.name}')

    def run(self,feed):
        # infer.py feeds {'image':[1,3,H,W]} plus {'geometry':[1,6]} for recognition, in that order.
        arrays=[np.ascontiguousarray(value[0],dtype=np.float32) for value in feed.values()]
        with self.net.create_extractor() as extractor:
            for index,array in enumerate(arrays):
                if extractor.input(f'in{index}',self.ncnn.Mat(array).clone()):
                    raise RuntimeError(f'NCNN rejected input in{index}')
            code,output=extractor.extract('out0')
            if code:
                raise RuntimeError(f'NCNN inference failed with code {code}')
            return np.array(output,dtype=np.float32)[None]


def use_ncnn():
    infer.open_session=NcnnSession


def main():
    use_ncnn()
    return infer.main()


if __name__=='__main__':
    raise SystemExit(main())
