"""50 Hz simulation commands. The only policy output is a paired B embedding."""
import numpy as np

from .palm import PalmControl
from .reference import vector
from .walk import Walk, limit, to_body

DT = 0.02
HAND_STEP = 0.005    # 0.25 m/s, below PalmControl's 0.45 m/s limit


def _keys(keys):
    return np.array([int(a in keys)-int(b in keys) for a, b in (('W','S'), ('A','D'), ('Q','E'))])


class _ManualWalk(Walk):
    """Mouse targets use Walk. Sticks command the velocity field directly in body axes."""

    def __init__(self, encoder, start):
        super().__init__(encoder, start)
        self.pointing = False
        self.request = np.zeros(3)
        self.yaw_offset = 0.
        self.turn_rate = 0.
        self.settling = 0
        self.cancelled = True

    def update(self, xy, yaw):
        if self.pointing:
            return super().update(xy, yaw)
        p = vector(xy, 2)
        if not np.isfinite(yaw):
            raise ValueError('invalid heading')
        if self.heading is None:
            self.heading = float(yaw)
        self.last = p.copy()
        self.hold = True
        self.filtered.fill(0.)
        self.pause = 0
        self.turn_rate += float(np.clip(self.request[2]-self.turn_rate, -.06, .06))
        self.yaw_offset += self.turn_rate * DT
        error = self.heading + self.yaw_offset - yaw
        error = np.arctan2(np.sin(error), np.cos(error))
        # Limit windup if a frozen policy cannot follow a sustained turn.
        clipped = np.clip(error, -.42, .42)
        self.yaw_offset += float(clipped-error)
        rate = 0. if self.cancelled else np.clip(self.turn_rate+2.*clipped, -1.1, 1.1)
        self.omega += float(np.clip(rate-self.omega, -.06, .06))
        desired = self.request[:2]
        if not self.cancelled and not self.settling and not self.request.any():
            # After braking, correct slow position drift without re-entering Walk's
            # minimum stepping speed or returning to the last moving reference.
            delta = self.target-p
            if np.linalg.norm(delta) > .05:
                desired = limit(to_body(delta, yaw)*1.5, .30)
        self.cmd += limit(desired-self.cmd, .076)
        return self.encoder(self.cmd, self.omega)


class _LivePalm(PalmControl):
    """Retain IK, slew and collision checks when a correction overshoots near the torso."""

    def from_feedback(self, target, measured):
        # PalmControl commits history only after checking the corrected reference.
        # Reduce the extra tracking correction on that tick, never the IK checks.
        gains = self.kp, self.ki, self.kd, self.lead
        integral = self.integral
        self.limited = False
        try:
            for gain in (1., .25, 0.):
                self.kp, self.ki, self.kd, self.lead = (k*gain for k in gains)
                self.integral = integral*gain
                try:
                    return super().from_feedback(target, measured)
                except ValueError as exc:
                    self.integral = integral
                    if str(exc) != 'collision in corrected reference' or gain == 0.:
                        raise
                    self.limited = True
        finally:
            self.kp, self.ki, self.kd, self.lead = gains


class LiveDriver:
    """One calibrated TaskLoop per session. step() precedes TaskLoop.command().

    position is from the selected feedback arm, never the viewer. A missing
    estimate hides the position and TaskLoop owns support loss and recovery.
    A stop cancels even while support is lost. A click is an edge, not a latch
    continuously resent by the UI.
    """

    def __init__(self, loop, mode):
        if mode not in ('mouse', 'joystick', 'keyboard'):
            raise ValueError('unknown live input')
        self.loop = loop
        self.mode = mode
        self.status = 'HOLD'
        self.resetting = False
        if loop.walk is not None:
            self.goal = loop.start[:2].copy()
            loop.walk = _ManualWalk(loop.encoder, self.goal)
        else:
            hand = loop.hand
            loop.hand = _LivePalm(hand.robot, hand.fixed, hand.sides, hand.frame,
                                  kp=hand.kp, ki=hand.ki, kd=hand.kd, lead=hand.lead)
            self.selection = (0,)

    def step(self, packet):
        keys = set(packet.get('keys', ()))
        stop = bool(packet.get('stop') or 'SPACE' in keys or not packet.get('focused', True))
        if self.loop.walk is not None:
            return self._walk(packet, keys, stop)
        return self._hand(packet, keys, stop)

    def _walk(self, packet, keys, stop):
        walk = self.loop.walk
        position = packet.get('position')
        p = None if position is None else vector(position, 3)[:2]
        if stop:
            walk.pointing = False
            walk.cancelled = True
            walk.request.fill(0.)
            walk.turn_rate = 0.
            walk.settling = 0
        elif self.mode == 'mouse':
            if packet.get('point') is not None and p is not None:
                self.goal = vector(packet['point'], 2).copy()
                walk.pointing = True
                walk.cancelled = False
                self.status = 'TARGET {:.2f} {:.2f} m'.format(*self.goal)
        else:
            axes = vector(packet['axes'], 3) if self.mode == 'joystick' else _keys(keys)
            speed = .87 if packet.get('boost') else .78
            walk.request[:2] = limit(np.clip(axes[:2], -1., 1.), 1.)*speed
            walk.request[2] = np.clip(axes[2], -1., 1.) * (.60 if packet.get('boost') else .50)
            if walk.request.any():
                walk.cancelled = False
                walk.settling = 18
                if p is not None:
                    # A short velocity arrow for display only. B receives no
                    # moving position error while an axis is active.
                    yaw = 0. if walk.heading is None else walk.heading + walk.yaw_offset
                    self.goal = p + .25*to_body(walk.request[:2], -yaw)
                self.status = 'BODY {:.2f} {:.2f} m/s  TURN {:.2f} rad/s'.format(*walk.request)
            elif walk.settling and p is not None:
                self.goal = p.copy()
                walk.settling -= 1
                self.status = 'BRAKE' if walk.settling else 'HOLD'
        if walk.cancelled:
            if p is not None:
                self.goal = p.copy()
            self.status = 'STOP' if stop else 'HOLD'
        return self.goal.copy()

    def _hand(self, packet, keys, stop):
        hand = self.loop.hand
        n = len(hand.sides)
        if stop:
            self.resetting = False
            self.status = 'HOLD'
            return hand.goal.copy()
        if n == 2:
            for key, selection in [('1', (0,)), ('2', (1,)), ('3', (0, 1))]:
                if key in keys:
                    self.selection = selection
        label = '+'.join(hand.sides[i].upper() for i in self.selection)
        delta = _keys(keys).astype(float)
        delta[2] *= -1.   # Q lowers, E raises
        delta = HAND_STEP*limit(delta, 1.) + vector(packet.get('drag', (0.,)*3), 3)
        if 'R' in keys:
            self.resetting = True
        elif np.any(delta):
            self.resetting = False
        candidate = hand.goal.copy()
        self.status = label
        if self.resetting:
            steps = hand.anchor - hand.goal
            candidate += np.array([limit(step, HAND_STEP) for step in steps])
            self.resetting = bool(np.linalg.norm(candidate-hand.anchor) > 1e-6)
            self.status = 'RESET'
        elif np.any(delta):
            move = limit(np.clip(delta, -.1, .1), HAND_STEP)
            for i in self.selection:
                # Keep live commands within the standing task's local reach.
                # Projection permits tangential motion along the boundary.
                requested = candidate[i] + move - hand.anchor[i]
                offset = limit(requested, .18)
                # The elbow is already close to the torso at rest. Limit inward
                # displacement in the starting torso frame even for world tasks.
                axis = np.array([0., 1., 0.]) if hand.frame == 'torso' else hand.rot[:, 1]
                outward = axis if hand.sides[i] == 'left' else -axis
                offset += max(0., -.010 - float(offset @ outward)) * outward
                if np.linalg.norm(offset-requested) > 1e-8:
                    self.status = label + ' LIMIT'
                candidate[i] = hand.anchor[i] + offset
        else:
            return candidate
        # Reuse the exact one-tick IK test without advancing policy or controller
        # history. A rejected input cannot accumulate an unreachable command.
        desired = hand.neutral.copy()
        desired[hand.selected] = candidate
        _, residual = hand.ik(desired, hand.checked, 5)
        if not np.isfinite(residual).all():
            raise ValueError('invalid IK residual')
        if residual.max() > .003 or hand.collides():
            self.status = label + ' LIMIT'
            self.resetting = False
            return hand.goal.copy()
        return candidate
