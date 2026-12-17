"""Input watchdog and GLFW mapping checks. No gamepad or display required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'robojudo/tasks'))
from live_input import Gamepad, InputGate, checked, neutral


def backend():
    g=Mock(JOYSTICK_1=0,JOYSTICK_LAST=15,GAMEPAD_AXIS_LEFT_Y=1,GAMEPAD_AXIS_LEFT_X=0,
           GAMEPAD_AXIS_RIGHT_X=2,GAMEPAD_BUTTON_B=1,GAMEPAD_BUTTON_RIGHT_BUMPER=5, DISCONNECTED=20)
    g.joystick_present.side_effect=lambda i:i==3
    g.get_gamepad_state.return_value=SimpleNamespace(axes=[1.,-.575,.09],buttons=[0,1,0,0,0,1])
    return g


def event(t,**kw):
    return {**neutral(),'focused':True,'time':t,**kw}


class InputTests(unittest.TestCase):
    def test_standard(self):
        g=backend()
        pad=Gamepad(g)
        self.assertEqual(pad.device,3)
        axes,boost,stop=pad.read()
        self.assertTrue(stop and boost)
        self.assertAlmostEqual(axes[0],.5)
        self.assertEqual(axes[1:],[-1.,0.])
        # Even if a different device has already reused the slot, require a new run.
        g.set_joystick_callback.call_args.args[0](3,20)
        with self.assertRaises(RuntimeError):
            pad.read()

    def test_raw_and_failures(self):
        g=backend()
        g.joystick_is_gamepad.return_value=False
        with self.assertRaises(RuntimeError):
            Gamepad(g)
        g.get_joystick_axes.return_value=([1.,-1.,0.],3)
        self.assertEqual(Gamepad(g,3,[2,0,1]).read(),([0.,-1.,1.],False,False))
        with self.assertRaises(ValueError):
            Gamepad(g,3,[2,0,3]).read()
        g.get_joystick_axes.return_value=([1.,float('nan'),0.],3)
        with self.assertRaises(ValueError):
            Gamepad(g,3,[2,0,1]).read()

    def test_braking(self):
        gate=InputGate()
        drive=[1.,0.,0.]
        self.assertTrue(gate.sample([event(0,axes=drive)],0)['stop'])
        self.assertEqual(gate.sample([event(.01),event(.02,axes=drive)],.02)['axes'],drive)
        self.assertTrue(gate.sample([event(.03,focused=False),event(.04,axes=drive)],.04)['stop'])
        self.assertTrue(gate.sample([event(.05,axes=drive)],.05)['stop'])
        gate.sample([event(.06)],.06)
        self.assertTrue(gate.sample([event(.07,stop=True,axes=drive)],.07)['stop'])
        self.assertFalse(gate.sample([event(.09)],.09)['stop'])
        self.assertTrue(gate.sample([],.30)['stop'])
        self.assertTrue(gate.sample([event(.31,axes=drive)],.31)['stop'])
        self.assertTrue(gate.sample([event(.32,quit=True)],.32)['stop'])
        self.assertTrue(gate.closed)

    def test_not_repeated(self):
        gate=InputGate()
        p=gate.sample([event(0),event(.01,keys=['2'],point=[1.,0.],drag=[.01,0.,0.]),event(.02)],.02)
        self.assertEqual(p['point'],[1.,0.])
        self.assertIn('2',p['keys'])
        self.assertEqual(p['drag'][0],.01)
        self.assertEqual(gate.sample([],.04),neutral())
        self.assertNotIn('position',checked(dict(p,position=[1,2,3])))
        with self.assertRaises(ValueError):
            gate.sample([event(.01)],.05)
        with self.assertRaises(RuntimeError):
            gate.sample([{'error':'disconnect'}],.06)


if __name__=='__main__':
    unittest.main(verbosity=2)
