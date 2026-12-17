"""GLFW standard gamepad polling and the live simulation's input watchdog."""
import math


def _deadzone(value, threshold=.15):
    v=float(value)
    if not math.isfinite(v) or abs(v)>1.001:
        raise ValueError('Invalid joystick axis')
    return math.copysign(min(1., max(0., abs(v)-threshold)/(1.-threshold)), v)


class Gamepad:
    """An ID refers to one GLFW device for the lifetime of the run. No hot reassignment."""
    def __init__(self, glfw, device=None, raw=None):
        self.glfw=glfw
        self.raw=raw
        ids=range(glfw.JOYSTICK_1,glfw.JOYSTICK_LAST+1) if device is None else [device]
        self.device=next((i for i in ids if glfw.joystick_present(i)
                          and (raw is not None or glfw.joystick_is_gamepad(i))),None)
        if self.device is None:
            raise RuntimeError('No matching GLFW gamepad. Connect a controller before launch, '
                               'or use --joystick-id N --joystick-axes Y X RX for a raw stick.')
        self.lost=False
        glfw.set_joystick_callback(self._connection)

    def _connection(self,device,event):
        if device==self.device and event==self.glfw.DISCONNECTED:
            self.lost=True

    def read(self):
        g=self.glfw
        if self.lost or not g.joystick_present(self.device):
            raise RuntimeError('Joystick disconnected. Restart with a centered controller.')
        if self.raw is None:
            state=g.get_gamepad_state(self.device)
            if state is None:
                raise RuntimeError('GLFW lost gamepad state')
            values=state.axes
            ids=(g.GAMEPAD_AXIS_LEFT_Y,g.GAMEPAD_AXIS_LEFT_X,g.GAMEPAD_AXIS_RIGHT_X)
            boost=bool(state.buttons[g.GAMEPAD_BUTTON_RIGHT_BUMPER])
            brake=bool(state.buttons[g.GAMEPAD_BUTTON_B])
        else:
            values,n=g.get_joystick_axes(self.device)
            ids=self.raw
            if not values or min(ids)<0 or max(ids)>=n:
                raise ValueError(f'Joystick has {n} axes, cannot use {ids}')
            boost=brake=False
        return [-_deadzone(values[i]) for i in ids],boost,brake


def neutral(reason=''):
    return dict(keys=[],axes=[0.,0.,0.],boost=False,point=None,drag=[0.,0.,0.],
                stop=bool(reason),reason=reason)


def checked(packet):
    """Copy control fields only. Never take an estimate or pose from an input source."""
    out=neutral()
    keys=packet['keys']
    if not isinstance(keys,list) or not all(isinstance(k,str) for k in keys):
        raise ValueError('Invalid keys')
    out.update(keys=list(keys),boost=bool(packet['boost']),stop=bool(packet['stop']),
               reason=str(packet.get('reason','')))
    for key,n in [('axes',3),('drag',3),('point',2)]:
        if key=='point' and packet[key] is None:
            continue
        values=[float(v) for v in packet[key]]
        if len(values)!=n or not all(math.isfinite(v) for v in values):
            raise ValueError(f'Invalid {key}')
        if key=='axes' and max(map(abs,values))>1:
            raise ValueError('Axis outside [-1,1]')
        out[key]=values
    if out['stop']:
        return neutral(out['reason'] or 'brake')
    return out


class InputGate:
    """Continuous states persist for at most 200 ms. Clicks and drag deltas are consumed once."""
    TIMEOUT=.20

    def __init__(self):
        self.last=None
        self.state=neutral('center controls')
        self.armed=False
        self.closed=False

    def sample(self,events,now):
        point=None
        drag=[0.,0.,0.]
        pressed=set()
        brake=''
        for event in events:
            if 'error' in event:
                raise RuntimeError(event['error'])
            if event.get('quit'):
                self.closed=True
                return neutral('exit')
            stamp=float(event['time'])
            if not math.isfinite(stamp) or stamp>now+.01 or (self.last is not None and stamp<self.last):
                raise ValueError('Invalid input clock')
            if self.last is not None and stamp-self.last>self.TIMEOUT:
                self.armed=False
                brake='input timeout'
            self.last=stamp
            p=checked(event)
            keys=set(p['keys'])
            if not event['focused'] or p['stop'] or 'SPACE' in keys or now-stamp>self.TIMEOUT:
                self.armed=False
                brake='focus lost' if not event['focused'] else 'brake'
            if not self.armed:
                self.state=neutral(brake or 'center controls')
                if not brake and not any(p['axes']) and not keys and not p['boost'] and not any(p['drag']):
                    self.armed=True
                else:
                    continue
            if p['point'] is not None:
                point=p['point']
            drag=[a+b for a,b in zip(drag,p['drag'])]
            pressed.update(keys.intersection({'R','1','2','3'}))
            self.state=dict(p,point=None,drag=[0.,0.,0.])
        if self.last is None or now-self.last>self.TIMEOUT:
            self.armed=False
            self.state=neutral('input timeout')
        if self.state['stop']:
            return self.state.copy()
        return dict(self.state,keys=sorted(set(self.state['keys'])|pressed),point=point,drag=drag)
