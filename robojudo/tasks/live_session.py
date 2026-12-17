"""Local 50 Hz task input and a separate, non-blocking GLFW display."""
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import time

from .live_input import InputGate, checked


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


class WindowInput:
    def __init__(self, loop, args, first):
        self.gate=InputGate()
        self.sock, child=socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.proc=None
        self.log=(args.out/'viewer.log').open('x')
        try:
            script=Path(__file__).resolve().parents[2]/'scripts/ufo_task_window.py'
            xml=Path(loop.robot.env.xml).resolve()
            spec=dict(xml=str(xml),meshes=str((args.meshes or xml.parent/'meshes').resolve()),
                      task=args.task,mode=args.input,sides=args.sides,frame=args.frame,
                      title=f'UFO | {args.model} | {args.task} | {args.input} | {args.feedback}',
                      device=args.joystick_id,raw=args.joystick_axes,first=first)
            self.proc=subprocess.Popen([sys.executable,'-B',str(script),str(child.fileno())],
                                       pass_fds=(child.fileno(),),stdin=subprocess.DEVNULL,
                                       stdout=self.log,stderr=subprocess.STDOUT)
            child.close()
            self.sock.settimeout(30.)
            self.sock.send(_encode(spec))
            ready=self.sock.recv(65536)
            if not ready or not json.loads(ready).get('ready'):
                reason=json.loads(ready).get('error') if ready else 'window process exited'
                raise RuntimeError(f'{reason} (see viewer.log)')
            self.ready=time.monotonic()
            self.sock.setblocking(False)
        except BaseException:
            child.close()
            self.close()
            raise

    def read(self):
        events=[]
        for _ in range(256):
            try:
                b=self.sock.recv(65536)
            except BlockingIOError:
                break
            if not b:
                raise RuntimeError('Lost task window, see viewer.log')
            event=json.loads(b)
            events.append(event)
            if event.get('quit') or 'error' in event:
                break
        now=time.monotonic()
        item=self.gate.sample(events,now)
        if self.gate.closed:
            return None
        last=self.ready if self.gate.last is None else self.gate.last
        if now-last>2:
            raise RuntimeError('Task window unresponsive for 2 s')
        return item

    def show(self,frame):
        try:
            self.sock.send(_encode(frame))
        except (BlockingIOError, BrokenPipeError, ConnectionResetError):
            # Only display snapshots may be dropped. read() handles faults and close requests.
            pass

    def close(self):
        try:
            self.sock.send(b'close',socket.MSG_DONTWAIT)
        except OSError:
            pass
        self.sock.close()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        self.log.close()


def load_inputs(a):
    """For paired experiments, replay only operator commands, never measured robot states."""
    path=a.replay_input
    original=json.loads((path/'request.json').read_text())
    for key in ('input','task','frame','sides','start','joints','yaw_deg'):
        if json.loads(json.dumps(getattr(a,key)))!=original[key]:
            raise ValueError(f'Input replay needs the same {key}')
    rows=[]
    with (path/'input.jsonl').open() as stream:
        for i,line in enumerate(stream):
            x=json.loads(line)
            if i>=15000 or x['tick']!=i:
                raise ValueError('Invalid input sequence')
            rows.append(checked(x['command']))
    if not rows or len(rows)!=json.loads((path/'summary.json').read_text())['steps']:
        raise ValueError('Incomplete input log')
    return rows


class Interaction:
    def __init__(self,a,loop,commands):
        from .live_driver import LiveDriver
        self.loop=loop
        self.driver=LiveDriver(loop,a.input)
        self.label=f'{a.model} / {a.feedback}'
        self.commands=commands
        self.mode=a.input
        self.reason='replay_end' if commands is not None else 'time_limit'
        self.stops=0
        self.interactive=commands is None
        self.log=(a.out/'input.jsonl').open('x')
        self.window=None
        try:
            if self.interactive:
                goal=loop.start[:2] if loop.walk else loop.hand.anchor
                self.window=WindowInput(loop,a,self._frame(loop.start,goal,'READY'))
        except BaseException:
            self.log.close()
            raise

    def _frame(self,qpos,goal,status):
        estimate=self.loop.estimate()
        return dict(qpos=qpos.tolist(),goal=goal.tolist(),
                    estimate=None if estimate is None else estimate[0].tolist(),
                    status=f'{self.label}   {status}')

    def step(self,i,oracle):
        item=self.window.read() if self.window else self.commands[i]
        if item is None:
            self.reason='window_closed'
            return None
        self.stops+=int(item['stop'])
        feedback=self.loop.estimate() if oracle is None else oracle
        goal=self.driver.step(dict(item,position=None if feedback is None else feedback[0]))
        self.status=item['reason'] or self.driver.status
        if feedback is None:
            self.status='SUPPORT LOST'
        row=dict(tick=i,command=item,status=self.status)
        if self.loop.walk:
            row.update(body_request=self.loop.walk.request.tolist())
        self.log.write(_encode(row).decode()+'\n')
        if not i%50:
            self.log.flush()
        return goal

    def show(self,qpos,goal):
        if self.loop.walk and self.mode!='mouse':
            # The post-step pose anchors only the display arrow and its replay.
            # Do not turn drift between H and the renderer into apparent speed.
            w,x,y,z=qpos[3:7]
            yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
            vx,vy=self.loop.walk.request[:2]
            c,s=math.cos(yaw),math.sin(yaw)
            goal[0]=qpos[0]+.25*(c*vx-s*vy)
            goal[1]=qpos[1]+.25*(s*vx+c*vy)
        if self.window:
            limited=getattr(self.loop.hand,'limited',False)
            status=self.status+' LIMIT' if limited and 'LIMIT' not in self.status else self.status
            self.window.show(self._frame(qpos,goal,status))

    def close(self):
        self.log.close()
        if self.window:
            self.window.close()
