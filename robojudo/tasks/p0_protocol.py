"""Strict task messages and a bounded, single-writer inbox for the simulator."""
from collections import OrderedDict, deque
import json
import math
import secrets
from threading import Lock
from time import monotonic

# Linear SI units, seconds and degrees at the API boundary, radians inside the controller.
EMPTY = {'stop', 'estop', 'reset'}
FIELDS = {
    'walk': {'vx': (-.5, .5), 'vy': (-.4, .4), 'yaw_rate': (-45, 45), 'duration': (.1, 2.)},
    'goto': {'x': (-3., 3.), 'y': (-3., 3.), 'yaw': (-360., 360.)},
    'step': {'dx': (-.5, .5), 'dy': (-.5, .5), 'dyaw': (-90., 90.)},
    'posture': {'height': (-.12, 0.), 'roll': (-8., 8.), 'pitch': (-12., 12.)},
    'reach': {'dx': (-.35, .35), 'dy': (-.35, .35), 'dz': (-.35, .35),
              'roll': (-30., 30.), 'pitch': (-30., 30.), 'yaw': (-30., 30.)},
    'fb': {'duration': (.2, 2.), 'weight': (0., 1.)},
}


def validate(raw, fb=()):
    if not isinstance(raw, dict) or not isinstance(raw.get('action'), str):
        raise ValueError('expected an object with action')
    action = raw['action']
    if action not in FIELDS and action not in EMPTY:
        raise ValueError('unknown action')
    spec = FIELDS.get(action, {})
    msg = {'action': action}
    if action == 'reach':
        msg.update(side=raw.get('side', 'left'), frame=raw.get('frame', 'torso'),
                   auto_step=raw.get('auto_step', False))
        if msg['side'] not in ('left', 'right', 'both') or msg['frame'] not in ('world', 'torso'):
            raise ValueError('invalid hand or frame')
        if type(msg['auto_step']) is not bool or (msg['auto_step'] and msg['frame'] != 'world'):
            raise ValueError('automatic stepping requires a world-frame target')
    if action == 'fb':
        msg.update(name=raw.get('name'), method=raw.get('method', 'reward'))
        if not isinstance(msg['name'], str) or msg['name'] not in fb or msg['method'] not in ('goal', 'reward'):
            raise ValueError('unknown or unavailable FB command')
    if set(raw) - set(spec) - set(msg):
        raise ValueError('unexpected command fields')
    if action == 'goto' and not {'x', 'y'} <= raw.keys():
        raise ValueError('goto requires x and y')
    if action == 'step' and len(raw) == 1:
        raise ValueError('step needs a displacement or rotation')
    for name, (lo, hi) in spec.items():
        if action == 'goto' and name == 'yaw' and name not in raw:
            continue
        value = raw.get(name, {'duration': .4, 'weight': 1.}.get(name, 0.))
        if type(value) not in (int, float) or not lo <= value <= hi or not math.isfinite(value):
            raise ValueError(f'{name} must be a finite number in [{lo}, {hi}]')
        msg[name] = float(value)
    if action == 'goto' and math.hypot(msg['x'], msg['y']) > 3.:
        raise ValueError('target outside 3 m simulation workspace')
    return msg


def parse_json(payload):
    def distinct(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError('duplicate command field')
        return d
    return json.loads(payload, object_pairs_hook=distinct)


class Conflict(Exception):
    pass


class Inbox:
    """The simulator is the sole consumer. Never queue motion behind a stop or reset."""
    def __init__(self, names=()):
        self.names = tuple(names)
        self.token = secrets.token_hex(24)
        self.lock = Lock()
        self.serial = 0
        self.pending = None
        self.latched = False
        self.history = deque(maxlen=20)
        self.results = OrderedDict()
        self.published = 0.
        self.state = {'phase': 'BOOTING', 'valid': False}

    def submit(self, raw):
        msg = validate(raw, self.names)
        cmd = msg['action']
        with self.lock:
            if (self.latched or self.state['phase'] == 'FAULT') and cmd not in ('reset', 'estop'):
                raise Conflict('simulation latched, reset required')
            if cmd not in EMPTY and (monotonic()-self.published > .8 or not self.state['valid']):
                raise Conflict('no recent valid measurement')
            if self.pending:
                prev, old, _ = self.pending
                if cmd != 'estop' and (old['action'] in EMPTY or cmd not in EMPTY):
                    raise Conflict('another command is pending')
                self._event(prev, old['action'], 'STOPPED', 'superseded before execution', 0.)
            self.serial += 1
            if cmd in ('estop', 'reset'):
                self.latched = True
            self.pending = self.serial, msg, monotonic()
            self.results[self.serial] = dict(id=self.serial, action=cmd, phase='PENDING')
            if len(self.results) > 256:
                self.results.popitem(last=False)
            return self.serial

    def take(self):
        with self.lock:
            item, self.pending = self.pending, None
            return item

    def _event(self, seq, action, phase, detail, t):
        row = dict(id=seq, action=action, time=round(t, 3), phase=phase, detail=detail)
        self.history.append(row)
        # Session faults after completion must not change the result already returned to a client.
        if seq in self.results and self.results[seq]['phase'] in ('PENDING', 'RUNNING'):
            self.results[seq] = row

    def event(self, *args):
        with self.lock:
            self._event(*args)

    def publish(self, current):
        with self.lock:
            self.published = monotonic()
            self.state = current
            if current['phase'] == 'FAULT':
                self.latched = True
            elif current['action'] == 'reset' and not self.pending:
                self.latched = False

    def snapshot(self):
        with self.lock:
            row = dict(self.state, log=list(self.history), token=self.token, fb=self.names)
            if monotonic()-self.published > .8:
                row.update(valid=False, hz=0., detail='stale simulation state')
            return row

    def result(self, seq):
        with self.lock:
            return self.results.get(seq)
