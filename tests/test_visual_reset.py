"""B reset generation fencing and fresh-only reconstruction, without hardware."""
from collections import deque
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robojudo.video.visual_reset import VisualResetClient, VisualResetServer, ACK
from robojudo.video.vision_source import Frame
from robojudo.video.teacher import TeacherVisionWorker, FastTeacherVisionWorker
from test_ufo_teacher import bare_worker


@pytest.mark.parametrize('cls', [TeacherVisionWorker, FastTeacherVisionWorker])
def test_reset_discards_features_context_teacher_history_and_pre_reset_capture(cls):
    worker = bare_worker(cls)
    list(worker.process([Frame(0,None,1.,0.),Frame(1,None,1.1,1/30)], finalize=False))
    old_session = worker.session_id
    worker.last_box = worker.detected_box = np.ones(4)
    worker._missing_frames = 6
    worker._last_valid_reference = ('old',)
    tracker = Mock()
    worker.detector = SimpleNamespace(predictor=SimpleNamespace(trackers=[tracker]))
    class Server:
        cutoff = float('-inf')
        def poll(self, w):
            if self.cutoff < 0:
                w.reset_for_calibration()
                self.cutoff = 2.
                return True
            return False
    worker.reset_server = Server()
    before = len(worker.head.calls)
    batches = list(worker.process([Frame(2,None,1.9,2/30),Frame(3,None,2.1,3/30)], finalize=False))
    assert len(batches) == 1 and batches[0][-1][0].source_frame_id == 3
    assert len(worker.head.calls) == before + 1
    assert worker.session_id != old_session
    assert all(sample.source_frame_id == 3 for sample in worker.samples)
    assert worker.last_box is None and worker._missing_frames == 0
    tracker.reset.assert_called_once()


def test_ack_retry_idempotent_and_rejects_old_held_or_unacknowledged_packets(monkeypatch):
    monkeypatch.setattr('robojudo.video.visual_reset.time.monotonic', lambda: 10.)
    client = VisualResetClient(Mock(), 'test')
    request = client.request()
    item = SimpleNamespace(session_id=2,capture_time=10.1,held=False,person_lost=False,eof=False)
    assert not client.accept(item)
    client.acknowledge(ACK + json.dumps(dict(id='wrong',session_id=2,reset_at=10.)).encode())
    assert not client.accept(item)
    client.acknowledge(ACK + json.dumps(dict(id=request,session_id=2,reset_at=10.)).encode())
    assert client.accept(item)
    for field,value in [('session_id',1),('capture_time',9.99),('held',True),('person_lost',True),('eof',True)]:
        assert not client.accept(SimpleNamespace(**{**vars(item),field:value}))
    client.ready = True
    assert client.accept(SimpleNamespace(**{**vars(item),'session_id':3,'person_lost':True}))
    assert not client.accept(SimpleNamespace(**{**vars(item),'capture_time':9.9}))
    assert client.request() != request and client.session is None and not client.ready


def test_reset_server_retries_do_not_clear_new_history_twice(monkeypatch):
    monkeypatch.setattr('robojudo.video.visual_reset.time.monotonic', lambda: 20.)
    request = json.dumps(dict(command='reset',id='a'*32)).encode()
    server = object.__new__(VisualResetServer)
    server.responses,server.cutoff = {},float('-inf')
    server.socket = Mock()
    server.socket.recvfrom.side_effect = [(request,'control'),(request,'control'),BlockingIOError()]
    worker = SimpleNamespace(reset_for_calibration=Mock(),session_id=17)
    assert server.poll(worker)
    worker.reset_for_calibration.assert_called_once()
    assert server.socket.sendto.call_count == 2
    assert worker.visual_reset_id == 'a'*32 and server.cutoff == 20.

from test_ufo_amo import pipeline, amo, cycle, run_for


def reset_capable_controls(p):
    source = {'visual_reset_ready':False,'visual_reset_id':None, 'held':False}
    requests=[]
    def request():
        requests.append(str(len(requests)+1))
        source.update(visual_reset_id=requests[-1],visual_reset_ready=False)
        return requests[-1]
    controller=p.test_controls.controllers['LatentCtrl'].inst
    controller.supports_visual_reset=True
    controller.request_visual_reset=request
    original=p.test_controls.get_ctrl_data
    def get(data):
        ctrl=original(data)
        ctrl.LatentCtrl.update(source)
        return ctrl
    p.test_controls.get_ctrl_data=get
    return source,requests


def test_B_waits_in_amo_for_new_reference_and_restarts_again_from_tracking(pipeline):
    p=pipeline
    amo(p)
    source,requests=reset_capable_controls(p)
    p.test_controls.valid=False
    cycle(p,{'B':True})
    assert p.real_state=='RESETTING_VISION' and requests==['1']
    for _ in range(35): cycle(p,{'B':True})  # a held B is not repeated
    assert requests==['1'] and p.counts['UFO_inferences']==0
    p.test_controls.valid=True
    source['visual_reset_ready']=True
    source['held']=True
    cycle(p)
    assert p.real_state=='RESETTING_VISION'
    source['held']=False
    cycle(p)
    assert p.real_state=='SETTLING'
    run_for(p,1.1)
    assert p.real_state=='TRACKING'
    cycle(p,{'B':True})
    assert p.real_state=='RESETTING_VISION' and requests==['1','2']
    cycle(p,{'R2':True,'B':True})
    assert p.real_state=='STOPPED' and len(requests)==2


def test_visual_reset_cancel_timeout_and_no_late_automatic_handoff(pipeline):
    p=pipeline
    amo(p)
    source,requests=reset_capable_controls(p)
    cycle(p,{'B':True})
    cycle(p,{'Y':True})
    assert p.real_state=='TO_AMO'
    source['visual_reset_ready']=True
    run_for(p,.6)
    assert p.real_state=='AMO' and p.counts['UFO_inferences']==0
    cycle(p,{'B':True,'Y':True})
    assert len(requests)==1
    cycle(p)
    cycle(p,{'B':True})
    run_for(p,5.6)
    assert p.real_state=='AMO' and not p._fault_stop
    assert p.counts['visual_reset_timeouts']==1 and p.counts['UFO_inferences']==0

from test_ufo_heading_state import pipeline as heading_pipeline


def test_heading_calibration_anchors_only_new_visual_session(heading_pipeline):
    p=heading_pipeline
    amo(p)
    source,requests=reset_capable_controls(p)
    cycle(p,{'B':True})
    run_for(p,.6)
    assert p.real_state=='RESETTING_VISION' and p.estimator.epoch==0
    source.update(visual_reset_ready=True,session_id=17)
    cycle(p)
    assert p.real_state=='SETTLING' and p._calibration_visual_session==17
    run_for(p,.55)
    assert p.real_state=='CALIBRATING'
    p.estimator.ready=True
    cycle(p)
    run_for(p,.55)
    assert p.real_state=='TRACKING' and p.policy.policy.alignment.session==17
    cycle(p,{'B':True})
    assert p.real_state=='RESETTING_VISION' and p.policy.policy.alignment is None
    cycle(p,{'X':True})
    run_for(p,.55)
    assert p.real_state=='AMO' and not p._fault_stop


def test_socket_reset_roundtrip_filters_old_generation_and_requires_new_capture(monkeypatch):
    import socket, tempfile, time
    from pathlib import Path
    from robojudo.video.visual_reset import ENV
    from robojudo.controller.latent_ctrl import LatentCtrl
    from robojudo.controller.ctrl_cfgs import LatentCtrlCfg
    from robojudo.video.latent_packet import encode_packet
    with tempfile.TemporaryDirectory(prefix='ufo-reset-',dir='/tmp') as folder:
        control_path, reset_path = str(Path(folder)/'z'), str(Path(folder)/'reset')
        monkeypatch.setenv(ENV,reset_path)
        server=VisualResetServer(reset_path)
        ctrl=LatentCtrl(LatentCtrlCfg(source='socket',socket_path=control_path,variant='teacher'))
        tx=socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM)
        worker=bare_worker(TeacherVisionWorker)
        def send(session,seq,captured=None,held=False):
            z=np.zeros(256,np.float32);z[0]=16
            tx.sendto(encode_packet('teacher',seq,time.monotonic() if captured is None else captured,z,
                                    session_id=session,produced_time=time.monotonic(),held=held,
                                    root_position=[0,0,.8],root_quaternion=[1,0,0,0]),control_path)
        try:
            send(1,0)
            assert ctrl.get_data()['valid']
            rid=ctrl.request_visual_reset()
            send(1,1)
            assert not ctrl.get_data()['valid']
            assert server.poll(worker)
            send(worker.session_id,2,server.cutoff-.01)
            assert not ctrl.get_data()['valid']
            send(worker.session_id,3,held=True)
            assert not ctrl.get_data()['visual_reset_ready']
            send(worker.session_id,4)
            result=ctrl.get_data()
            assert result['valid'] and result['visual_reset_ready'] and result['visual_reset_id']==rid
            assert result['session_id']==worker.session_id
            send(1,100,server.cutoff-.001)
            assert ctrl.get_data()['frame_id']==4
            assert ctrl.request_visual_reset()!=rid
            assert server.poll(worker)
            send(worker.session_id,5)
            assert ctrl.get_data()['visual_reset_ready']
        finally:
            tx.close();ctrl.shutdown();server.close()
