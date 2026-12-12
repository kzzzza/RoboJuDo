"""Manual heading trim input; no model, transport or actuator ownership."""

import math


class ManualYawTrimInput:
    STEP_RAD = math.radians(5)
    KEYS = {"[": -1, "]": 1}

    def __init__(self):
        self.keys_down = set()
        self.stick_armed = False

    def poll(self, ctrl, *, active, remote):
        """Consume input even when inactive, so old requests cannot be queued.

        The stick must first be centered during TRACKING. Each excursion beyond
        0.5 produces one step; returning within 0.2 rearms it. Holding or moving
        directly from one extreme to the other cannot repeat a step.
        """
        if remote:
            value = float(ctrl.get("UnitreeCtrl", {}).get("axes", {}).get("RightX", 0.0))
            if not math.isfinite(value):
                raise ValueError("Nonfinite yaw trim stick")
            if not active:
                self.stick_armed = False
                return 0
            if abs(value) <= 0.2:
                self.stick_armed = True
            elif abs(value) >= 0.5 and self.stick_armed:
                self.stick_armed = False
                return 1 if value > 0 else -1
            return 0
        steps = 0
        for event in ctrl.get("KeyboardCtrl", {}).get("keyboard_event", []):
            key = event["name"].lower()
            if key not in self.KEYS:
                continue
            if event["pressed"]:
                if key not in self.keys_down and active:
                    steps += self.KEYS[key]
                self.keys_down.add(key)
            else:
                self.keys_down.discard(key)
        return steps
