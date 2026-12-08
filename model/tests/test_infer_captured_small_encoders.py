import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from infer_captured_small_encoders import crop_with_geometry, class_counts, read_video_frame


def test_crop_margin_clamps_and_geometry_uses_original_image():
    rgb=np.zeros((100,200,3),dtype=np.uint8)
    crop,box,geo=crop_with_geometry(rgb,[0,10,50,20],.08)
    assert box==[0,6,54,34] and crop.size==(54,28)
    assert geo[0]==pytest.approx(54/200) and geo[1]==pytest.approx(28/100)


def test_class_counts_include_zeros_and_all_objects():
    assert class_counts([{'label':'A'},{'label':'B'},{'label':'A'}],['A','B','C'])=={'A':2,'B':1,'C':0}
    assert class_counts([],['A'])=={'A':0}


def test_invalid_crop_or_frame_rejected(tmp_path):
    with pytest.raises(ValueError):crop_with_geometry(np.zeros((10,10,3),np.uint8),[30,30,2,2],0)
    with pytest.raises(ValueError):read_video_frame(tmp_path/'missing.mp4',-1)


def test_video_without_fps_rejected_instead_of_inventing_timestamps(tmp_path,monkeypatch):
    import infer_captured_small_encoders as runtime
    class NoFPSCapture:
        released=False
        def isOpened(self):return True
        def get(self,key):return 0.
        def read(self):return False,None
        def release(self):self.released=True
    cap=NoFPSCapture();monkeypatch.setattr(runtime.cv2,'VideoCapture',lambda path:cap)
    with pytest.raises(ValueError,match='FPS'):
        runtime.process_video(None,tmp_path/'input.mp4',tmp_path/'out.mp4',tmp_path/'out.jsonl')
    assert cap.released
