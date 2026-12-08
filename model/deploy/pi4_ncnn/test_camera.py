import sys, json
from pathlib import Path
import numpy as np, cv2, pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import camera

def scene(pills=(),brightness=0,noise=0,seed=0):
    img=np.full((720,960,3),90,np.int16)+brightness
    for x,y in pills: cv2.circle(img,(x,y),28,(200+brightness,)*3,-1)
    if noise: img+=np.random.default_rng(seed).integers(-noise,noise+1,img.shape,np.int16)
    return np.clip(img,0,255).astype(np.uint8)

def feed(gate,frame,n,start,dt=.1):
    return [gate.update(frame,start+i*dt) for i in range(n)]

def settled_gate(frame,**kw):
    gate=camera.MotionGate(**kw)
    feed(gate,frame,10,0.)
    return gate

def test_first_run_waits_for_settle_frames():
    gate=camera.MotionGate(settle_frames=5)
    assert feed(gate,scene(),8,0.)==[None]*5+['first']+[None]*2

def test_static_noisy_scene_never_retriggers():
    gate=settled_gate(scene([(200,200)],noise=6))
    assert all(gate.update(scene([(200,200)],noise=6,seed=i),1+i*.1) is None for i in range(30))

def test_one_added_small_pill_triggers_once_after_settle():
    gate=settled_gate(scene([(200,200)]))
    assert feed(gate,scene([(200,200),(600,400)]),12,2.)==[None]*5+['changed']+[None]*6

def test_removed_pill_triggers():
    gate=settled_gate(scene([(200,200),(600,400)]))
    assert 'changed' in feed(gate,scene([(200,200)]),12,2.)

def test_global_brightness_change_is_ignored():
    gate=settled_gate(scene([(200,200)]))
    assert feed(gate,scene([(200,200)],brightness=40),12,2.)==[None]*12

def test_moving_object_is_not_captured_until_it_stops():
    gate=settled_gate(scene())
    moving=[gate.update(scene([(100+60*i,300)]),2+i*.1) for i in range(10)]
    assert moving==[None]*10
    assert 'changed' in feed(gate,scene([(640,300)]),8,4.)

def test_short_pause_does_not_trigger():
    gate=settled_gate(scene(),settle_frames=5)
    assert feed(gate,scene([(300,300)]),4,2.)==[None]*4
    assert feed(gate,scene([(600,300)]),4,3.)==[None]*4

def test_periodic_refresh_only_when_still():
    gate=settled_gate(scene(),refresh_seconds=30)
    assert gate.update(scene(),20.) is None
    assert gate.update(scene(),31.) == 'refresh'
    assert gate.update(scene(),32.) is None
    assert gate.update(scene([(300,300)]),70.) is None  # moving frame

def test_refresh_zero_disables():
    gate=settled_gate(scene(),refresh_seconds=0)
    assert gate.update(scene(),10000.) is None

@pytest.mark.parametrize('kw',[dict(settle_frames=0),dict(pixel_threshold=0),dict(change_fraction=0),dict(change_fraction=2),dict(settle_fraction=-1),dict(refresh_seconds=-1)])
def test_invalid_parameters(kw):
    with pytest.raises(ValueError): camera.MotionGate(**kw)

class Fake:
    def __init__(self,fail=False): self.calls=0; self.fail=fail
    def predict(self,image):
        self.calls+=1
        if self.fail: raise RuntimeError('boom')
        return dict(count=self.calls,scene_status='OK',detections=[],objects=[],class_counts=None,timing_ms=dict(total_ms=5.))

def frames(n,frame): return [(i,i*.1,frame) for i in range(n)]

def test_run_calls_predictor_only_on_gate(tmp_path):
    fake=Fake()
    stats=camera.run(frames(40,scene()),fake,camera.MotionGate(),tmp_path/'o')
    assert (fake.calls,stats['frames'],stats['inferences'],stats['errors'])==(1,40,1,0)
    rows=[json.loads(l) for l in (tmp_path/'o'/'events.jsonl').read_text().splitlines()]
    assert len(rows)==1 and rows[0]['frame']==5 and rows[0]['trigger']=='first' and rows[0]['count']==1
    assert (tmp_path/'o'/'frame_000005.jpg').is_file() and (tmp_path/'o'/'frame_000005.json').is_file()

def test_run_without_gate_infers_every_frame(tmp_path):
    fake=Fake()
    assert camera.run(frames(7,scene()),fake,None,tmp_path)['inferences']==7

def test_run_error_is_recorded_and_retried(tmp_path):
    fake=Fake(fail=True)
    stats=camera.run(frames(20,scene()),fake,camera.MotionGate(),tmp_path)
    assert stats['errors']==fake.calls>=2
    row=json.loads((tmp_path/'events.jsonl').read_text().splitlines()[0])
    assert row['count'] is None and row['scene_status']=='ERROR'

def test_video_file_source(tmp_path):
    p=str(tmp_path/'v.avi'); w=cv2.VideoWriter(p,cv2.VideoWriter_fourcc(*'MJPG'),10,(960,720))
    for _ in range(12): w.write(scene())
    w.release()
    got=list(camera.read_frames(p))
    assert [g[0] for g in got]==list(range(12)) and got[10][1]==pytest.approx(1.0)

def test_missing_source_raises(tmp_path):
    with pytest.raises(RuntimeError): list(camera.read_frames(str(tmp_path/'no.mp4')))

def test_live_reader_returns_latest_frame_not_backlog():
    class Cap:
        def __init__(self): self.i=0
        def read(self):
            import time; time.sleep(.005); self.i+=1
            return (self.i<=100), np.full((4,4,3),min(self.i,255),np.uint8)
        def release(self): pass
    import time
    seen=[]
    for _,_,f in camera.latest_frames(Cap()):
        seen.append(int(f[0,0,0])); time.sleep(.05)
    assert len(seen)<40 and seen==sorted(set(seen))

def test_small_camera_shake_does_not_retrigger():
    base=scene([(200,200),(600,400),(400,500)])
    gate=settled_gate(base)
    shaken=[np.roll(base,(dy,dx),(0,1)) for dx,dy in [(4,0),(0,-4),(5,5),(-5,3),(3,-4),(0,0)]*5]
    assert [gate.update(f,2+i*.1) for i,f in enumerate(shaken)]==[None]*30

def test_settle_requires_time_at_high_frame_rate():
    gate=settled_gate(scene(),settle_frames=5,settle_seconds=.5)
    assert feed(gate,scene([(300,300)]),20,2.,dt=1/60)==[None]*20
    assert 'changed' in feed(gate,scene([(300,300)]),20,2.34,dt=1/60)

def test_negative_settle_seconds_rejected():
    with pytest.raises(ValueError): camera.MotionGate(settle_seconds=-1)

def test_slow_creeping_object_is_not_still():
    fixed=[(150,150),(750,150),(150,600)]
    gate=settled_gate(scene(fixed))
    creeping=[gate.update(scene(fixed+[(250+2*i,400)]),2+i/60) for i in range(180)]
    assert creeping==[None]*180

def test_larger_shake_is_compensated():
    base=scene([(200,200),(600,400),(400,500)])
    gate=settled_gate(base)
    moved=np.roll(base,(12,-18),(0,1))
    assert feed(gate,moved,12,2.)==[None]*12

def test_added_small_pill_still_triggers_while_camera_shifted():
    old=[(200,200),(600,400),(400,500)]
    gate=settled_gate(scene(old))
    moved=np.roll(scene(old+[(750,250)]),(6,-6),(0,1))
    assert 'changed' in feed(gate,moved,12,2.)
