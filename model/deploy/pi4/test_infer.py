import importlib.util
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location('pi4_infer', Path(__file__).with_name('infer.py'))
module = importlib.util.module_from_spec(spec)
# This module does not exist initially: run tests before implementing.
spec.loader.exec_module(module)


def test_geometry_matches_training_formula():
    geo = module.geometry((10, 20, 50, 40), (100, 80))
    expected = [.4, .25, np.hypot(.4, .25), np.sqrt(.4*.25), 2., np.log1p(np.hypot(40,20))/10]
    np.testing.assert_allclose(geo, expected, rtol=1e-6)


def test_recognition_padding_and_normalization():
    image = Image.new('RGB', (40,20), (100,150,200))
    tensor = module.recognition_tensor(image)
    assert tensor.shape == (1,3,336,336)
    expected = (np.array([100,150,200])/255 - [.485,.456,.406])/[.229,.224,.225]
    np.testing.assert_allclose(tensor[0,:,0,0], expected, atol=1e-6)
    assert tensor.dtype == np.float32


def test_letterbox_and_restore_coordinates():
    rgb = np.zeros((200,400,3), dtype=np.uint8)
    tensor, ratio, pad = module.detector_tensor(rgb)
    assert tensor.shape == (1,3,640,640)
    boxes = np.array([[16,176,160,304]], dtype=np.float32)
    actual = module.restore_boxes(boxes,ratio,pad,(400,200))
    np.testing.assert_allclose(actual, [[10,10,100,90]], atol=1e-5)


def test_nms_keeps_one_of_overlapping_and_separate_box():
    # decoded YOLO output cx cy width height objectness class_probability
    prediction = np.array([[[20,20,20,20,.9,.9], [21,20,20,20,.8,.9], [80,80,10,10,.7,.9]]],dtype=np.float32)
    result = module.decode_detections(prediction,.45,.45)
    assert result.shape == (2,5)
    np.testing.assert_allclose(result[0], [10,10,30,30,.9],atol=1e-6)


def test_empty_detections_and_gate():
    empty = module.decode_detections(np.zeros((1,2,6),np.float32),.45,.45)
    assert empty.shape == (0,5)
    assert module.scene_status(0) == 'NO_DETECTION'
    assert module.scene_status(1) == 'SINGLE_BOX'
    assert module.scene_status(2) == 'MULTIPLE_BOXES'


def test_invalid_image_and_bad_crop():
    with pytest.raises(ValueError): module.detector_tensor(np.zeros((0,0,3),np.uint8))
    with pytest.raises(ValueError): module.crop_bounds((10,10,10,10),(100,100))


def test_preprocessing_matches_existing_torchvision_pipeline():
    # PC-side regression test; torch is not a dependency of infer.py.
    import sys
    from torchvision import transforms
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
    from train_recognition_dinov2_scale_v3 import pad_to_square, extract_geo_features
    rng=np.random.default_rng(42)
    image=Image.fromarray(rng.integers(0,256,(89,142,3),dtype=np.uint8))
    norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    rec=transforms.Compose([transforms.Lambda(pad_to_square),transforms.Resize((336,336),interpolation=transforms.InterpolationMode.BICUBIC),transforms.ToTensor(),norm])
    defect=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),norm])
    np.testing.assert_allclose(module.recognition_tensor(image),rec(image).numpy()[None],atol=1e-6)
    np.testing.assert_allclose(module.defect_tensor(image),defect(image).numpy()[None],atol=1e-6)
    expected=extract_geo_features(dict(img_w=400,img_h=300,crop_left=20,crop_top=10,crop_right=150,crop_bottom=90))
    np.testing.assert_allclose(module.geometry((20,10,150,90),(400,300)),expected,atol=1e-7)


def test_single_class_nms_matches_repository_yolov7():
    import sys
    import torch
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'vendor/yolov7'))
    from utils.general import non_max_suppression
    raw=np.array([[[20,20,20,20,.9,.9], [21,20,20,20,.8,.9], [80,80,10,10,.8,.1]]],np.float32)
    expected=non_max_suppression(torch.from_numpy(raw.copy()),.45,.45)[0].numpy()[:,:5]
    actual=module.decode_detections(raw,.45,.45)
    np.testing.assert_allclose(actual,expected,atol=1e-6)


@pytest.mark.parametrize('number', [0,1,3])
def test_count_only_counts_every_separate_fragment(tmp_path,monkeypatch,number):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps({'format_version':1,'recognition_name':'captured5'}))
    raw=np.array([[[40+100*i,100,20,20,.30,.01] for i in range(number)]],np.float32).reshape(1,number,6)
    calls=[]
    def detector_only(path,feeds,threads):
        calls.append(path.name)
        assert path.name=='detector.onnx', 'Counting must not load recognition/defect models'
        return raw, {'load_ms':0.,'inference_ms':0.}
    monkeypatch.setattr(module,'run_session',detector_only)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',count_only=True)
    assert result['count']==number==result['box_count']==len(result['objects'])
    assert [o['object_id'] for o in result['objects']]==list(range(1,number+1))
    assert result['detector_config']['confidence']==.25
    assert result['detector_config']['nms_iou']==.45
    assert 'recognition' not in result and 'defect' not in result
    assert calls==['detector.onnx']
    assert module.annotate(Image.new('RGB',(640,640)),result).shape==(1005,960,3)


def test_defective_single_object_still_counts_as_one(tmp_path,monkeypatch):
    import json
    metadata=dict(format_version=1,recognition_name='captured5',classes=['test'],
                  geo_mean=[0]*6,geo_std=[1]*6,defect_threshold=.4)
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    def run(path,feeds,threads):
        outputs={'detector.onnx':np.array([[[320,320,50,50,.8,.1]]],np.float32),
                 'recognition.onnx':np.array([[1.]],np.float32),
                 'defect.onnx':np.array([[-10.,10.]],np.float32)}
        return outputs[path.name], {'load_ms':0.,'inference_ms':0.}
    monkeypatch.setattr(module,'run_session',run)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',defect_model='effnet_v2s')
    assert result['count']==1
    assert result['defect']['status']=='DEFECTIVE'
    assert result['objects'][0]['bbox']==[295.,295.,50.,50.]


def test_nms_iou_is_configurable_for_touching_objects():
    raw=np.array([[[20,20,20,20,.9,.1],[25,20,20,20,.8,.1]]],np.float32)
    assert len(module.decode_detections(raw,.25,.45))==1
    assert len(module.decode_detections(raw,.25,.8))==2


def test_cli_unreadable_image_is_error_not_zero_count(tmp_path):
    import json
    import subprocess
    import sys
    output=tmp_path/'result.json'
    run=subprocess.run([sys.executable,str(Path(__file__).with_name('infer.py')),
                        '--image',str(tmp_path/'missing.jpg'),'--output',str(output),
                        '--count-only'],capture_output=True,text=True)
    assert run.returncode != 0
    result=json.loads(output.read_text())
    assert result['count'] is None
    assert result['scene_status']=='ERROR'


def test_multiple_objects_are_classified_and_counted_by_class(tmp_path,monkeypatch):
    import json
    metadata=dict(format_version=1,recognition_name='captured5',classes=['A','B','C'],
                  geo_mean=[0]*6,geo_std=[1]*6,defect_threshold=.4)
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    raw=np.array([[[100,100,40,40,.9,.1],[300,100,40,40,.8,.1],[500,100,40,40,.7,.1]]],np.float32)
    monkeypatch.setattr(module,'run_session',lambda *a:(raw,{'load_ms':1.,'inference_ms':2.}))
    calls=[]
    def many(path,feeds,threads):
        inputs=list(feeds);calls.append(path.name)
        assert len(inputs)==3
        if path.name=='recognition.onnx':
            assert all(x['image'].shape==(1,3,336,336) and x['geometry'].shape==(1,6) for x in inputs)
            return [np.array([z],np.float32) for z in [[9,0,0],[0,9,0],[0,9,0]]],{'load_ms':1.,'inference_ms':3.}
        return [np.array([z],np.float32) for z in [[9,0],[0,9],[9,0]]],{'load_ms':1.,'inference_ms':3.}
    monkeypatch.setattr(module,'run_session_many',many,raising=False)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',defect_model='effnet_v2s')
    assert result['count']==3
    assert result['class_counts']=={'A':1,'B':2,'C':0}
    assert sum(result['class_counts'].values())==result['classified_count']==3
    assert result['unclassified_count']==0
    assert [o['recognition']['label'] for o in result['objects']]==['A','B','B']
    assert [o['defect']['status'] for o in result['objects']]==['NORMAL','DEFECTIVE','NORMAL']
    assert calls==['recognition.onnx','defect.onnx']
    assert 'recognition' not in result  # no ambiguous whole-image label


def test_multi_skip_defect_still_classifies_all_objects(tmp_path,monkeypatch):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='test',classes=['B'],geo_mean=[0]*6,geo_std=[1]*6)))
    raw=np.array([[[100,100,20,20,.9,.1],[300,300,20,20,.8,.1]]],np.float32)
    monkeypatch.setattr(module,'run_session',lambda *a:(raw,{}))
    def many(path,feeds,threads):
        assert path.name=='recognition.onnx'
        return [np.array([[1.]],np.float32) for _ in feeds],{}
    monkeypatch.setattr(module,'run_session_many',many,raising=False)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',defect=False)
    assert result['class_counts']=={'B':2}
    assert all('defect' not in o for o in result['objects'])


def test_model_session_is_loaded_once_for_multiple_static_batch_crops(monkeypatch,tmp_path):
    import sys
    from types import SimpleNamespace
    calls=[]
    class Session:
        def __init__(self,*a,**kw):calls.append('load')
        def run(self,outputs,feed):
            calls.append('run')
            return [feed['image']+1]
    fake=SimpleNamespace(SessionOptions=lambda:SimpleNamespace(),
                         ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),InferenceSession=Session)
    monkeypatch.setitem(sys.modules,'onnxruntime',fake)
    feeds=({'image':np.array([[i]],np.float32)} for i in range(3))
    (tmp_path/'test.onnx').write_bytes(b'x')
    outputs,timing=module.run_session_many(tmp_path/'test.onnx',feeds,2)
    assert calls==['load','run','run','run']
    assert [int(x[0,0]) for x in outputs]==[1,2,3]
    assert timing['load_ms']>=0 and timing['inference_ms']>=0


def test_empty_full_pipeline_has_zero_per_class_without_loading_classifier(tmp_path,monkeypatch):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='test',classes=['A','B'])))
    def detector_only(path,*args):
        assert path.name=='detector.onnx'
        return np.zeros((1,0,6),np.float32),{}
    monkeypatch.setattr(module,'run_session',detector_only)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base')
    assert result['count']==result['classified_count']==result['unclassified_count']==0
    assert result['class_counts']=={'A':0,'B':0}


def test_dust_policy_matches_shared_algorithm():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from src.common.counting_dust import filter_dust as reference
    rng=np.random.default_rng(20261125)
    fixtures=[[],[dict(bbox=[0,0,10,10],score=.3)]]
    anchors=[dict(bbox=[i*100,0,100,100],score=.8) for i in range(3)]
    fixtures += [anchors+[dict(bbox=[0,200,10,100],score=.49)],
                 anchors+[dict(bbox=[0,200,10,100],score=.50)]]
    for _ in range(50):
        fixtures.append([dict(bbox=[0,0,int(rng.integers(1,200)),int(rng.integers(1,200))],score=float(rng.random())) for _ in range(int(rng.integers(0,20)))])
    for objects in fixtures:
        assert module.filter_dust(objects)==reference(objects)


@pytest.mark.parametrize('enabled,expected',[(False,4),(True,3)])
def test_optional_dust_filter_runs_before_per_class_recognition(tmp_path,monkeypatch,enabled,expected):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='test',classes=['B'],geo_mean=[0]*6,geo_std=[1]*6)))
    raw=np.array([[[100,100,100,100,.9,.1],[300,100,100,100,.8,.1],
                   [500,100,100,100,.75,.1],[100,400,10,10,.3,.1]]],np.float32)
    monkeypatch.setattr(module,'run_session',lambda *a:(raw,{}))
    def many(path,feeds,threads):
        assert path.name=='recognition.onnx'
        feeds=list(feeds);assert len(feeds)==expected
        return [np.array([[1.]],np.float32) for _ in feeds],{}
    monkeypatch.setattr(module,'run_session_many',many)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',defect=False,suppress_dust=enabled)
    assert result['raw_count']==4
    assert result['count']==result['box_count']==expected
    assert result['class_counts']=={'B':expected}
    assert result['classified_count']==expected
    assert len(result['dust_candidates'])==4-expected
    assert result['needs_dust_review']==enabled
    assert [o['object_id'] for o in result['objects']]==list(range(1,expected+1))
    assert len(result['raw_detections'])==4


def test_no_anchor_dust_policy_preserves_fragment_and_flags_review(tmp_path,monkeypatch):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='test')))
    raw=np.array([[[100,100,10,10,.3,.1]]],np.float32)
    monkeypatch.setattr(module,'run_session',lambda *a:(raw,{}))
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',count_only=True,suppress_dust=True)
    assert result['count']==result['raw_count']==1
    assert result['needs_dust_review'] is True
    assert result['dust_candidates']==[]
    assert result['dust_policy']['applied'] is False


def test_runtime_config_validation_and_saved_defaults(tmp_path):
    import json
    config=tmp_path/'runtime-config.json'
    assert module.load_runtime_config(config)==module.DEFAULT_CONFIG
    config.write_text(json.dumps({'confidence':.3,'suppress_dust':True,'threads':2}))
    actual=module.load_runtime_config(config)
    assert actual['confidence']==.3 and actual['suppress_dust'] is True
    assert actual['threads']==2 and actual['count_only'] is False
    for bad in [{'confidence':0},{'threads':True},{'suppress_dust':'yes'},{'typo':1}]:
        with pytest.raises(ValueError):module.validate_runtime_config(bad)


def test_explicit_missing_config_is_not_silently_ignored(tmp_path):
    import subprocess,sys
    result=subprocess.run([sys.executable,str(Path(__file__).with_name('infer.py')),
                           '--config',str(tmp_path/'missing-config.json'),
                           '--image',str(tmp_path/'missing-image.jpg')],capture_output=True,text=True)
    assert result.returncode != 0
    assert 'Config does not exist' in result.stderr


def test_runtime_config_accepts_detector_and_refine_roi():
    assert module.DEFAULT_CONFIG['detector']=='yolo11n' and module.DEFAULT_CONFIG['refine_roi'] is True
    actual=module.validate_runtime_config({'detector':'yolov7','refine_roi':False})
    assert actual['detector']=='yolov7' and actual['refine_roi'] is False


def test_runtime_config_rejects_unknown_detector():
    for bad in [{'detector':'yolov5'},{'refine_roi':'yes'},{'detector':None}]:
        with pytest.raises(ValueError):module.validate_runtime_config(bad)


def test_decode_yolo11_matches_ultralytics_nms():
    pytest.importorskip('ultralytics')
    import torch
    from ultralytics.utils.nms import non_max_suppression
    rng=np.random.default_rng(7)
    raw=np.zeros((1,5,8400),np.float32)
    raw[0,:4]=rng.uniform(20,600,(4,8400));raw[0,2:4]=rng.uniform(10,80,(2,8400))
    raw[0,4]=rng.uniform(0,.04,8400)
    for i,(cx,cy,s) in enumerate([(100,100,.9),(104,100,.8),(300,300,.6),(500,120,.1),(502,120,.07)]):
        raw[0,:5,i]=[cx,cy,40,40,s]
    expected=non_max_suppression(torch.from_numpy(raw.copy()),.05,.45,nc=1)[0].numpy()[:,:5]
    actual=module.decode_yolo11(raw,.05,.45)
    assert actual.shape==expected.shape==(3,5) or actual.shape==expected.shape
    np.testing.assert_allclose(actual,expected,atol=1e-3)


def test_decode_yolo11_empty_and_bad_shape():
    assert module.decode_yolo11(np.zeros((1,5,100),np.float32),.25,.45).shape==(0,5)
    with pytest.raises(ValueError):module.decode_yolo11(np.zeros((1,6,100),np.float32))


def _obj(box,score=.9):
    return dict(bbox=list(box),score=score,category_id=1)


def _roi_scenarios():
    big=_obj([100,100,200,200],.9);other=_obj([600,100,100,100],.9)
    weak=_obj([120,120,80,80],.1)
    two=lambda roi:[_obj([70,70,100,100],.9),_obj([170,170,100,100],.9)]
    one=lambda roi:[_obj([10,10,60,60],.9)]
    def boom(roi):raise RuntimeError('session failed')
    return [([big,other],[big,other,weak],(1000,1000),two,3),
            ([big,other],[big,other,weak],(1000,1000),one,3),
            ([big,other],[big,other,weak],(1000,1000),boom,3),
            ([big,other],[big,other,weak],(1000,1000),two,0),
            ([big],[big],(1000,1000),two,3),
            ([],[],(1000,1000),two,3)]


def test_roi_policy_matches_shared_algorithm():
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from src.common import counting_roi as reference
    assert module.ROI_POLICY==reference.POLICY
    results=[]
    for strong,weak,size,crop,budget in _roi_scenarios():
        mine=module.refine_count(list(strong),list(weak),size,crop,budget)
        theirs=reference.refine_count(list(strong),list(weak),size,crop,budget)
        assert mine==theirs
        results.append(mine)
    assert len(results[0]['detections'])==3 and results[0]['events'][0]['accepted']
    assert len(results[1]['detections'])==2


def test_roi_crop_error_preserves_original_and_records_reason():
    strong,weak,size,crop,budget=_roi_scenarios()[2]
    result=module.refine_count(list(strong),list(weak),size,crop,budget)
    assert result['detections']==strong
    assert 'RuntimeError' in result['events'][0]['reason'] and not result['events'][0]['accepted']


class FakeSession:
    """Stands in for an ONNX session; returns queued outputs and records feed keys."""
    def __init__(self,outputs):
        self.outputs=list(outputs);self.feeds=[]
    def run(self,feed):
        self.feeds.append(sorted(feed))
        out=self.outputs.pop(0)
        if isinstance(out,Exception):raise out
        return out


def _yolo11_output(rows,n=8400):
    raw=np.zeros((1,5,max(n,len(rows))),np.float32)
    for i,(cx,cy,w,h,s) in enumerate(rows):raw[0,:,i]=[cx,cy,w,h,s]
    return raw


def _yolo11_setup(tmp_path,monkeypatch,outputs):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='test',classes=['A'])))
    session=FakeSession(outputs);opened=[]
    monkeypatch.setattr(module,'open_session',lambda path,threads:(opened.append(Path(path).name),session)[1])
    monkeypatch.setattr(module,'run_session_many',lambda *a:pytest.fail('classifier must not load'))
    return session,opened


S=640/340
CLUSTER=[(320,320,200,200,.9),(350,350,80,80,.1)]
CROP=[((225+52.5-150)*S,(225+52.5-150)*S,105*S,105*S,.9),((315+52.5-150)*S,(315+52.5-150)*S,105*S,105*S,.9)]


def test_yolo11n_without_roi_ignores_weak_candidates(tmp_path,monkeypatch):
    session,opened=_yolo11_setup(tmp_path,monkeypatch,[_yolo11_output(CLUSTER)])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,count_only=True,refine_roi=False)
    assert result['count']==result['baseline_count']==1 and result['roi'] is None
    assert result['detector']=='yolo11n' and opened==['detector_yolo11n.onnx']
    assert session.feeds==[['images']]


def test_yolo11n_roi_replaces_touching_cluster_with_two_objects(tmp_path,monkeypatch):
    session,opened=_yolo11_setup(tmp_path,monkeypatch,[_yolo11_output(CLUSTER),_yolo11_output(CROP)])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,count_only=True)
    assert result['baseline_count']==1 and result['count']==2==len(result['objects'])
    assert result['roi']['roi_calls']==1 and result['roi']['events'][0]['accepted']
    assert [o['source'] for o in result['objects']]==['roi_refinement']*2
    assert opened==['detector_yolo11n.onnx'] and len(session.feeds)==2
    assert module.annotate(Image.new('RGB',(640,640)),result).shape[1]==960


def test_yolo11n_crop_failure_keeps_original_count(tmp_path,monkeypatch):
    _yolo11_setup(tmp_path,monkeypatch,[_yolo11_output(CLUSTER),RuntimeError('boom')])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,count_only=True)
    assert result['count']==1 and not result['roi']['events'][0]['accepted']
    assert 'RuntimeError' in result['roi']['events'][0]['reason']


def test_yolo11n_no_candidates_means_zero_count_and_no_roi_calls(tmp_path,monkeypatch):
    session,_=_yolo11_setup(tmp_path,monkeypatch,[_yolo11_output([])])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,count_only=True)
    assert result['count']==0 and result['scene_status']=='NO_DETECTION'
    assert result['roi']['roi_calls']==0 and len(session.feeds)==1


def test_dust_filter_sees_roi_refined_boxes(tmp_path,monkeypatch):
    _yolo11_setup(tmp_path,monkeypatch,[_yolo11_output(CLUSTER),_yolo11_output(CROP)])
    seen=[]
    original=module.filter_dust
    monkeypatch.setattr(module,'filter_dust',lambda objects,*a,**k:(seen.append(len(objects)),original(objects,*a,**k))[1])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,count_only=True,suppress_dust=True)
    assert seen==[2] and result['raw_count']==2 and result['baseline_count']==1


def test_missing_yolo11n_model_is_error_not_zero(tmp_path):
    import json,subprocess,sys
    bundle=tmp_path/'bundle';bundle.mkdir()
    (bundle/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='test',classes=['A'])))
    Image.new('RGB',(64,64)).save(tmp_path/'x.png')
    out=tmp_path/'r.json'
    run=subprocess.run([sys.executable,str(Path(__file__).with_name('infer.py')),'--bundle',str(bundle),
                        '--image',str(tmp_path/'x.png'),'--output',str(out),'--count-only'],capture_output=True,text=True)
    result=json.loads(out.read_text())
    assert run.returncode==1 and result['scene_status']=='ERROR' and result['count'] is None
    assert 'detector_yolo11n.onnx' in result['error']


def test_yolo11n_confidence_below_weak_floor_is_honored(tmp_path,monkeypatch):
    _yolo11_setup(tmp_path,monkeypatch,[_yolo11_output([(320,320,100,100,.03)])])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,count_only=True,confidence=.02,refine_roi=False)
    assert result['count']==1


def test_recognizer_config_default_is_dinov2_small_and_validated():
    assert module.DEFAULT_CONFIG['recognizer']=='dinov2_small'
    for name in ['dinov2_small','mobileclip2_s0','dinov2_base']:
        assert module.validate_runtime_config({'recognizer':name})['recognizer']==name
    for bad in [{'recognizer':'resnet'},{'recognizer':None}]:
        with pytest.raises(ValueError):module.validate_runtime_config(bad)


@pytest.mark.parametrize('name',['dinov2_base','dinov2_small','mobileclip2_s0'])
def test_recognition_preprocessing_matches_training_transform(name):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
    from train_captured_small_encoders import CapturedDataset
    encoder='mobileclip2_s0' if name=='mobileclip2_s0' else 'dinov2_small'
    reference=CapturedDataset([],np.zeros(6,np.float32),np.ones(6,np.float32),encoder,train=False).transform
    image=Image.fromarray(np.random.default_rng(3).integers(0,256,(89,142,3),dtype=np.uint8))
    spec=module.RECOGNIZERS[name]
    actual=module.recognition_tensor(image,spec['size'],spec['interpolation'],spec['normalize'])
    assert actual.shape==(1,3,spec['size'],spec['size']) and actual.dtype==np.float32
    np.testing.assert_allclose(actual,reference(image).numpy()[None],atol=1e-6)


@pytest.mark.parametrize('name,filename',[('dinov2_base','recognition.onnx'),('dinov2_small','recognition_dinov2_small.onnx'),
                                         ('mobileclip2_s0','recognition_mobileclip2_s0.onnx')])
def test_predict_uses_selected_recognizer_model(tmp_path,monkeypatch,name,filename):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='captured5',classes=['A','B'],
                                                         geo_mean=[0]*6,geo_std=[1]*6,defect_threshold=.4)))
    seen=[];sizes=[]
    def single(path,feed,threads):
        seen.append(Path(path).name)
        if 'detector' in Path(path).name:return np.array([[[320,320,50,50,.8,.1]]],np.float32),{}
        sizes.append(feed['image'].shape);return np.array([[0.,5.]],np.float32),{}
    monkeypatch.setattr(module,'run_session',single)
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer=name,defect=False)
    assert result['recognizer']==name and result['class_counts']=={'A':0,'B':1}
    assert filename in seen
    size=module.RECOGNIZERS[name]['size']
    assert sizes[-1]==(1,3,size,size)


def test_missing_model_file_names_the_file(tmp_path):
    with pytest.raises(FileNotFoundError,match='recognition_dinov2_small.onnx'):
        module.run_session_many(tmp_path/'recognition_dinov2_small.onnx',[],1)


class RoutedSession:
    def __init__(self,name):self.name=name
    def run(self,feed):
        if 'detector' in self.name:return _yolo11_output([(320,320,100,100,.9)])
        if 'recognition' in self.name:return np.array([[0.,5.]],np.float32)
        raise AssertionError(self.name)


def _routed_predictor_setup(tmp_path,monkeypatch):
    import json
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='captured5',classes=['A','B'],
                                                         geo_mean=[0]*6,geo_std=[1]*6,defect_threshold=.4)))
    loads=[]
    monkeypatch.setattr(module,'open_session',lambda path,threads:(loads.append(Path(path).name),RoutedSession(Path(path).name))[1])
    return loads


def test_predictor_loads_each_model_once_across_images(tmp_path,monkeypatch):
    loads=_routed_predictor_setup(tmp_path,monkeypatch)
    predictor=module.Predictor(tmp_path,defect=False,refine_roi=False)
    first=predictor.predict(Image.new('RGB',(640,640)));second=predictor.predict(Image.new('RGB',(640,640)))
    assert sorted(loads)==['detector_yolo11n.onnx','recognition_dinov2_small.onnx']
    assert first['count']==second['count']==1 and first['class_counts']==second['class_counts']=={'A':0,'B':1}
    assert first['timing_ms']['recognition']['load_ms']>=0 and second['timing_ms']['recognition']['load_ms']==0
    assert second['timing_ms']['detector']['load_ms']==0


def test_predictor_without_keep_loaded_reloads_every_image(tmp_path,monkeypatch):
    loads=_routed_predictor_setup(tmp_path,monkeypatch)
    predictor=module.Predictor(tmp_path,keep_loaded=False,defect=False,refine_roi=False)
    predictor.predict(Image.new('RGB',(640,640)));predictor.predict(Image.new('RGB',(640,640)))
    assert len(loads)==4


def test_predictor_keeps_models_by_default_except_the_large_dinov2_base(tmp_path):
    assert module.Predictor(tmp_path).keep_loaded is True
    assert module.Predictor(tmp_path,recognizer='mobileclip2_s0').keep_loaded is True
    assert module.Predictor(tmp_path,recognizer='dinov2_base').keep_loaded is False
    assert module.Predictor(tmp_path,recognizer='dinov2_base',keep_loaded=True).keep_loaded is True


def test_predictor_per_call_overrides_and_thread_override_rejected(tmp_path,monkeypatch):
    _routed_predictor_setup(tmp_path,monkeypatch)
    predictor=module.Predictor(tmp_path,defect=False,refine_roi=False)
    assert predictor.predict(Image.new('RGB',(640,640)),count_only=True)['class_counts'] is None
    with pytest.raises(ValueError):predictor.predict(Image.new('RGB',(640,640)),threads=2)
    with pytest.raises(ValueError):predictor.predict(Image.new('RGB',(640,640)),detector='nope')


def test_predictor_close_releases_sessions(tmp_path,monkeypatch):
    loads=_routed_predictor_setup(tmp_path,monkeypatch)
    predictor=module.Predictor(tmp_path,count_only=True,refine_roi=False)
    predictor.predict(Image.new('RGB',(640,640)));predictor.close();predictor.predict(Image.new('RGB',(640,640)))
    assert loads==['detector_yolo11n.onnx','detector_yolo11n.onnx']


def test_process_directory_writes_one_json_per_image_and_survives_a_bad_file(tmp_path,monkeypatch):
    import json
    bundle=tmp_path/'bundle';bundle.mkdir()
    loads=_routed_predictor_setup(bundle,monkeypatch)
    source=tmp_path/'in';source.mkdir();out=tmp_path/'out'
    Image.new('RGB',(640,640)).save(source/'a.jpg');Image.new('RGB',(640,640)).save(source/'b.png')
    (source/'broken.jpg').write_bytes(b'not an image');(source/'notes.txt').write_text('ignore')
    predictor=module.Predictor(bundle,count_only=True,refine_roi=False)
    seen=set()
    processed=module.process_directory(predictor,source,out,seen=seen,settle_seconds=0,annotate_images=True)
    assert sorted(p.name for p,_ in processed)==['a.jpg','b.png','broken.jpg']
    assert sorted(f.name for f in out.glob('*.json'))==['a.json','b.json','broken.json']
    assert json.loads((out/'broken.json').read_text())['scene_status']=='ERROR'
    assert json.loads((out/'a.json').read_text())['count']==1 and (out/'a.jpg').is_file() and not (out/'broken.jpg').exists()
    assert loads==['detector_yolo11n.onnx']
    assert module.process_directory(predictor,source,out,seen=seen,settle_seconds=0)==[]
    Image.new('RGB',(640,640)).save(source/'c.jpg')
    assert [p.name for p,_ in module.process_directory(predictor,source,out,seen=seen,settle_seconds=0)]==['c.jpg']


def test_process_directory_skips_files_still_being_written(tmp_path,monkeypatch):
    bundle=tmp_path/'bundle';bundle.mkdir();_routed_predictor_setup(bundle,monkeypatch)
    source=tmp_path/'in';source.mkdir()
    Image.new('RGB',(64,64)).save(source/'fresh.jpg')
    predictor=module.Predictor(bundle,count_only=True,refine_roi=False)
    assert module.process_directory(predictor,source,tmp_path/'out',seen=set(),settle_seconds=3600)==[]


def _annotation_texts(monkeypatch,result):
    texts=[]
    original=module.cv2.putText
    monkeypatch.setattr(module.cv2,'putText',lambda img,text,*a,**k:(texts.append(text),original(img,text,*a,**k))[1])
    module.annotate(Image.new('RGB',(640,640)),result)
    return texts


def test_annotated_frame_shows_fps_from_total_time(monkeypatch):
    result=dict(count=0,scene_status='NO_DETECTION',objects=[],detections=[],class_counts=None,timing_ms=dict(total_ms=500.))
    assert any('FPS: 2.00' in t and '500 ms' in t for t in _annotation_texts(monkeypatch,result))


def test_annotated_frame_without_timing_omits_fps(monkeypatch):
    for timing in [{},dict(total_ms=0.)]:
        result=dict(count=0,scene_status='NO_DETECTION',objects=[],detections=[],class_counts=None,timing_ms=timing)
        assert not any('FPS' in t for t in _annotation_texts(monkeypatch,result))


def test_defect_model_default_is_b2_and_validated():
    assert module.DEFAULT_CONFIG['defect_model']=='effnet_b2'
    assert module.DEFECTS['effnet_b2']==dict(file='defect_effnet_b2.onnx',size=256)
    assert module.DEFECTS['effnet_v2s']==dict(file='defect.onnx',size=224)
    import json
    assert json.loads(Path(module.__file__).with_name('runtime-config.json').read_text())['defect_model']=='effnet_b2'
    import pytest
    with pytest.raises(ValueError):module.validate_runtime_config(dict(defect_model='nope'))
    with pytest.raises(ValueError):module.predict(Image.new('RGB',(64,64)),'.',defect_model='nope')


def test_defect_tensor_size_follows_model():
    assert module.defect_tensor(Image.new('RGB',(50,80))).shape==(1,3,224,224)
    assert module.defect_tensor(Image.new('RGB',(50,80)),256).shape==(1,3,256,256)


def test_b2_defect_model_gets_256px_input_and_its_own_file(tmp_path,monkeypatch):
    import json
    metadata=dict(format_version=1,recognition_name='captured5',classes=['test'],
                  geo_mean=[0]*6,geo_std=[1]*6,defect_threshold=.4)
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    seen={}
    def run(path,feeds,threads):
        outputs={'detector.onnx':np.array([[[320,320,50,50,.8,.1]]],np.float32),
                 'recognition.onnx':np.array([[1.]],np.float32),
                 'defect.onnx':np.array([[-10.,10.]],np.float32),
                 'defect_effnet_b2.onnx':np.array([[-10.,10.]],np.float32)}
        if path.name.startswith('defect'):
            seen[path.name]=feeds['image'].shape
        return outputs[path.name],{'load_ms':0.,'inference_ms':0.}
    def many(path,feeds,threads):
        inputs=list(feeds)
        if path.name.startswith('defect'):
            seen[path.name]=inputs[0]['image'].shape
            return [np.array([[-10.,10.]],np.float32)],{'load_ms':0.,'inference_ms':0.}
        return [np.array([[1.]],np.float32)],{'load_ms':0.,'inference_ms':0.}
    monkeypatch.setattr(module,'run_session',run)
    monkeypatch.setattr(module,'run_session_many',many)
    for name,shape in [('effnet_b2',(1,3,256,256)),('effnet_v2s',(1,3,224,224))]:
        result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',defect_model=name)
        assert result['defect']['status']=='DEFECTIVE' and result['defect_model']==name
        assert seen[module.DEFECTS[name]['file']]==shape


def _notebook_defect_crop(rgb, boxes, index, bounds, mode, background):
    """Reference copy of make_defect_crop from nhan-dien-thuoc-anh-video-b2.ipynb."""
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in boxes[index]]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(width, x1), min(height, y1)
    if mode == 'tight' and x1 > x0 and y1 > y0:
        return Image.fromarray(rgb[y0:y1, x0:x1])
    left, top, right, bottom = bounds
    patch = rgb[top:bottom, left:right].copy()
    if mode == 'mask_others':
        hide = np.zeros(patch.shape[:2], bool)
        for j, (a0, b0, a1, b1) in enumerate(boxes):
            if j != index:
                hide[max(0, int(b0)-top):max(0, int(b1)-top), max(0, int(a0)-left):max(0, int(a1)-left)] = True
        hide[max(0, y0-top):max(0, y1-top), max(0, x0-left):max(0, x1-left)] = False
        patch[hide] = background
    return Image.fromarray(patch)


def test_defect_crop_modes_match_notebook_reference():
    rng=np.random.default_rng(3)
    rgb=rng.integers(0,255,(300,400,3),dtype=np.uint8)
    boxes=np.array([[50.4,60.2,150.7,170.9,.9],[140.,80.,230.,190.,.8],[300.,20.,380.,100.,.7]],np.float32)
    for mode in module.DEFECT_CROP_MODES:
        crops=module.defect_crops(Image.fromarray(rgb),boxes,mode)
        assert len(crops)==3
        ints=[tuple(int(v) for v in b[:4]) for b in boxes]
        outside=np.ones(rgb.shape[:2],bool)
        for a0,b0,a1,b1 in ints:outside[max(0,b0):max(0,b1),max(0,a0):max(0,a1)]=False
        background=np.median(rgb[outside],axis=0).astype(np.uint8)
        for i,box in enumerate(boxes):
            expected=_notebook_defect_crop(rgb,ints,i,module.crop_bounds(box[:4],(400,300)),mode,background)
            assert crops[i].size==expected.size
            np.testing.assert_array_equal(np.asarray(crops[i]),np.asarray(expected))
    assert module.defect_crops(Image.fromarray(rgb),boxes,'tight')[0].size!=module.defect_crops(Image.fromarray(rgb),boxes,'margin')[0].size


def test_defect_crop_mode_default_validation_and_use(tmp_path,monkeypatch):
    import json,pytest
    assert module.DEFAULT_CONFIG['defect_crop_mode']=='margin'
    assert json.loads(Path(module.__file__).with_name('runtime-config.json').read_text())['defect_crop_mode']=='margin'
    with pytest.raises(ValueError):module.validate_runtime_config(dict(defect_crop_mode='nope'))
    (tmp_path/'metadata.json').write_text(json.dumps(dict(format_version=1,recognition_name='captured5',classes=['t'],
                                                           geo_mean=[0]*6,geo_std=[1]*6,defect_threshold=.4)))
    sizes={}
    def run(path,feeds,threads):
        if path.name=='detector.onnx':return np.array([[[320,320,100,60,.8,.1]]],np.float32),{'load_ms':0.,'inference_ms':0.}
        if path.name.startswith('defect'):sizes['n']=feeds['image'].shape
        return (np.array([[1.]],np.float32) if path.name.startswith('recog') else np.array([[1.,2.]],np.float32)),{'load_ms':0.,'inference_ms':0.}
    monkeypatch.setattr(module,'run_session',run)
    called=[]
    real=module.defect_crops
    monkeypatch.setattr(module,'defect_crops',lambda im,b,m:(called.append(m),real(im,b,m))[1])
    result=module.predict(Image.new('RGB',(640,640)),tmp_path,detector='yolov7',recognizer='dinov2_base',defect_crop_mode='tight')
    assert called==['tight'] and result['defect_crop_mode']=='tight'
