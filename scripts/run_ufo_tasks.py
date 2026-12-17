"""Run explicit z commands in the RoboJuDo G1 simulator. Never opens a hardware channel."""
import argparse
import json
import os
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo
import sys
from pathlib import Path
from types import ModuleType

if __package__:
    from .setup_ufo_tasks import use_task_mujoco
else:
    from setup_ufo_tasks import use_task_mujoco

mj = use_task_mujoco()
ROOT = Path(__file__).resolve().parents[1]
for name in ["robojudo", "robojudo.environment", "robojudo.config", "robojudo.config.g1",
             "robojudo.config.g1.env", "robojudo.config.g1.policy"]:
    module = ModuleType(name)
    module.__path__ = [str(ROOT.joinpath(*name.split(".")))]
    sys.modules[name] = module

from robojudo.config.config_class import Config
from robojudo.config.global_path import ASSETS_DIR, ROOT_DIR, THIRD_PARTY_DIR

config = sys.modules["robojudo.config"]
config.Config, config.ASSETS_DIR = Config, ASSETS_DIR
config.ROOT_DIR, config.THIRD_PARTY_DIR = ROOT_DIR, THIRD_PARTY_DIR

import torch
from robojudo.tasks.sim import Simulator


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('task',choices=['walk','hand'])
    p.add_argument('--model',choices=['stable','192m'],default='stable')
    p.add_argument('--feedback',choices=['h','truth','shadow'],default='h')
    p.add_argument('--yaw',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--clock',action='store_true')
    p.add_argument('--input',choices=['joystick','mouse','keyboard'],
                   help='interactive simulation, automatically opens the task window')
    p.add_argument('--viewer',action='store_true',help='explicitly request the live --input window')
    p.add_argument('--joystick-id',type=int,choices=range(16),help='GLFW device ID (0-15)')
    p.add_argument('--joystick-axes',type=int,nargs=3,metavar=('Y','X','TURN'),
                   help='zero-based raw axes for an unmapped stick, negative is forward/left/CCW')
    p.add_argument('--replay-input',type=Path,metavar='RUN',
                   help='replay a completed live run with the same --input, without opening a window')
    p.add_argument('--target',type=float,nargs=2)
    p.add_argument('--switch',type=float,nargs=3,action='append',metavar=('TIME','X','Y'))
    p.add_argument('--left',type=float,nargs=3)
    p.add_argument('--right',type=float,nargs=3)
    p.add_argument('--joints',type=float,nargs=29)
    p.add_argument('--frame',choices=['torso','world'],default='torso')
    p.add_argument('--csv',type=Path)
    p.add_argument('--hands',choices=['left','right','both'])
    p.add_argument('--seconds',type=float)
    p.add_argument('--hold',type=float,default=1.)
    p.add_argument('--start',type=float,nargs=2,default=(0.,0.))
    p.add_argument('--yaw-deg',type=float,default=0.)
    p.add_argument('--asset-root',type=Path,help='paired offline assets, overrides individual asset locations')
    p.add_argument('--stable-dir',type=Path,default=ROOT/'.local/ufo_c_full4')
    p.add_argument('--stable-b',type=Path,default=ROOT/'.local/rgb_bfm/original_pipeline/models/ufo_g1/backward_encoder.onnx')
    p.add_argument('--new-assets',type=Path,default=ROOT/'.local/ufo_192m/assets')
    p.add_argument('--h-release',type=Path,default=ROOT/'.local/g1_h')
    p.add_argument('--meshes',type=Path)
    logs=p.add_mutually_exclusive_group()
    logs.add_argument('--output',type=Path,default=Path('.local/camera_demo'),
                      help='parent for a new run directory, relative to the RoboJuDo root')
    logs.add_argument('--out',type=Path,help='exact new directory, relative to the current directory')
    a=p.parse_args(argv)
    if a.asset_root:
        a.stable_dir=a.asset_root/'ufo_c_full4'
        a.stable_b=a.asset_root/'backward_encoder.onnx'
        a.new_assets=a.asset_root/'ufo_192m/assets'
        a.h_release=a.asset_root/'g1_h'
        a.meshes=a.asset_root/'g1_h/meshes'
    a.sides=tuple(k for k in ('left','right') if getattr(a,k) is not None)
    if (a.joystick_id is not None or a.joystick_axes) and a.input!='joystick':
        p.error('joystick options require --input joystick')
    if a.joystick_axes and (min(a.joystick_axes)<0 or len(set(a.joystick_axes))!=3):
        p.error('choose three distinct non-negative joystick axes')
    if a.viewer and (not a.input or a.replay_input):
        p.error('--viewer requires an interactive --input session')
    if a.replay_input and (not a.input or a.seconds is not None):
        p.error('replay needs --input and uses the recorded duration')
    if a.input:
        if a.sides or a.csv or a.target or a.switch:
            p.error('interactive commands cannot be combined with preset targets')
        if a.task=='walk':
            if a.hands or a.joints:
                p.error('walking and hand tasks are separate')
            a.target=a.start
        else:
            if a.input=='joystick':
                p.error('hand accepts --input mouse or keyboard')
            a.hands=a.hands or 'both'
            a.sides=('left','right') if a.hands=='both' else (a.hands,)
        if not a.replay_input:
            a.viewer=a.clock=True
        if a.seconds is None:
            a.seconds=300.
    elif a.task=='walk':
        if a.target is None or a.sides or a.hands or a.csv or a.joints:
            p.error('walk requires --target X Y and no hand options')
    else:
        if a.target or a.switch:
            p.error('hand and walk commands are independent')
        if a.csv and a.hands and not a.sides:
            a.sides=('left','right') if a.hands=='both' else (a.hands,)
        elif not a.sides or a.hands or a.csv:
            p.error('use --left and/or --right or --csv with --hands')
    if a.joints is not None:
        a.joints=list(map(float,a.joints))
    if a.seconds is None:
        a.seconds=7. if a.task=='walk' else 1.6
    return a


def _reserve(a):
    if a.out is not None:
        a.out.mkdir(parents=True,exist_ok=False)
        return a.out
    root=(ROOT/a.output).resolve()
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    name=f'run_{stamp}_{os.getpid()}'
    for i in range(1000):
        path=root/(name if not i else f'{name}_{i:02d}')
        try:
            path.mkdir(parents=True,exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise FileExistsError(f'No free run directory in {root}')


def run(a,sim=None):
    if sim and (sim.actor.model_name!=a.model or sim.actor.yaw_enabled!=a.yaw):
        raise ValueError('requested model differs from loaded simulator')
    a.out=_reserve(a)
    print(f'Logs: {a.out.resolve()}',flush=True)
    with (a.out/'control.log').open('x',encoding='utf-8') as log:
        print(f'UFO simulation task={a.task} model={a.model} feedback={a.feedback} yaw={a.yaw}',file=log)
        print(f'MuJoCo {mj.__version__} {mj.__file__}',file=log,flush=True)
        try:
            request=json.dumps(vars(a),default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x),indent=2)
            (a.out/'request.json').write_text(request)
            if a.feedback!='truth':
                use_task_mujoco(require_h=True)
            row=(sim or Simulator(a)).run(a,a.out)
            text=json.dumps(row,allow_nan=False,indent=2)
            metrics=dict(row,config='ufo_task_'+a.task,policy_version=a.model,
                         policy_steps=row['steps'],variant='explicit',fall_step=row['fall'])
            (a.out/'control_metrics.json').write_text(json.dumps(metrics,allow_nan=False,indent=2)+'\n')
            (a.out/'summary.json').write_text(text)
            print(text,file=log)
            return row
        except (Exception,KeyboardInterrupt) as e:
            traceback.print_exc(file=log)
            (a.out/'failure.txt').write_text(repr(e))
            raise


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result=run(parse())
    print(json.dumps(result,allow_nan=False,indent=2))
    if not result['motion_ok']:
        raise SystemExit(2)
    if not result['timing_ok']:
        raise SystemExit(3)
