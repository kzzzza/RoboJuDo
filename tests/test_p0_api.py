"""Run from the RoboJuDo root with python tests/test_p0_api.py [--assets DIR]."""
import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
import sys
from threading import Thread
from time import monotonic, sleep
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from ufo_task_client import UFOClient
from run_ufo_p0 import Session, Simulator, console, options, use_task_mujoco, torch
from robojudo.tasks.p0_protocol import Inbox, Conflict, validate, parse_json


class Contract(unittest.TestCase):
    def test_schema(self):
        for invalid in [None, {}, {'action':'unknown'}, {'action':'goto','x':1},
                        {'action':'walk','vx':True}, {'action':'fb','name':'forward'},
                        {'action':'step','dy':float('nan')}, {'action':'goto','x':3,'y':3},
                        {'action':'stop','vx':0}, {'action':'reach','auto_step':True},
                        {'action':'posture','height':.01}, {'action':'reach','frame':'map'}]:
            with self.assertRaises(ValueError):
                validate(invalid)
        with self.assertRaises(ValueError):
            parse_json('{"action":"walk","action":"reset"}')

    def test_single_writer(self):
        box = Inbox()
        state = dict(action='idle', phase='IDLE', valid=True)
        box.publish(state)
        cmd = box.submit(dict(action='walk'))
        with self.assertRaises(Conflict):
            box.submit(dict(action='step', dx=.1))
        stop = box.submit(dict(action='stop'))
        self.assertEqual(box.result(cmd)['phase'], 'STOPPED')
        self.assertEqual(box.take()[0], stop)
        self.assertEqual(box.result(stop)['phase'], 'PENDING')
        box.event(stop, 'stop', 'STOPPED', 'braked', .2)
        box.event(stop, 'stop', 'FAULT', 'sensor failed after completion', 1.)
        self.assertEqual(box.result(stop)['phase'], 'STOPPED')
        box.published -= .81
        self.assertFalse(box.snapshot()['valid'])
        with self.assertRaises(Conflict):
            box.submit(dict(action='walk'))

    def test_denied(self):
        box = Inbox()
        box.publish(dict(action='idle', phase='IDLE', valid=True))
        server = console(box, 0)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            for change, status in [({'Host':'example.org'}, 403), ({'Origin':'null'}, 403),
                                   ({'X-Control-Token':''}, 403), ({'Content-Type':'text/plain'}, 415),
                                   ({'Sec-Fetch-Site':'cross-site'}, 403), ({}, 400)]:
                conn = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
                headers = {'Content-Type':'application/json', 'X-Control-Token':box.token}
                headers.update(change)
                conn.request('POST', '/api/command', '{"action":"goto"}', headers)
                reply = conn.getresponse()
                reply.read()
                conn.close()
                self.assertEqual(reply.status, status)
            self.assertIsNone(box.take())
        finally:
            server.shutdown()
            server.server_close()
            worker.join()


def physical(assets, out):
    """Exercise the live HTTP transport against the actual calibrated MuJoCo loop."""
    _, args = options(['--asset-root', str(assets)])
    torch.set_num_threads(1)
    use_task_mujoco(require_h=True)
    out.mkdir(exist_ok=False)
    with (out/'control.log').open('x') as log, (out/'telemetry.jsonl').open('x') as trace:
        s = Session(Simulator(args), args, None, log, trace)
        s.publish()
        server = console(s.inbox, 0)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = UFOClient(server.server_port)

        def tick(n=1):
            for _ in range(n):
                start = monotonic()
                s.tick()
                sleep(max(.02-monotonic()+start, 0.))

        def execute(action, expected, **fields):
            seq = client.submit(dict(action=action, **fields))
            assert client.result(seq)['phase'] == 'PENDING'
            for i in range(650):
                tick()
                if i % 4 == 0:
                    result = client.result(seq)
                    if result['phase'] not in ('PENDING', 'RUNNING'):
                        print(json.dumps(result))
                        assert result['phase'] == expected, result
                        return
            raise AssertionError('no terminal state')
        try:
            conn = HTTPConnection('127.0.0.1', server.server_port, timeout=3)
            conn.request('GET', '/')
            page = conn.getresponse()
            assert page.status == 200 and b'/api/command' in page.read()
            conn.close()
            assert client.state()['valid'] and client.state()['fb'] == []
            first = client.submit(dict(action='walk', vx=.25, duration=1.5))
            tick(11)
            assert client.result(first)['phase'] == 'RUNNING'
            execute('stop', 'STOPPED')
            assert client.result(first)['phase'] == 'STOPPED'
            execute('estop', 'STOPPED')
            frozen = client.state()
            tick(3)
            assert not frozen['valid'] and frozen['steps'] == client.state()['steps']
            try:
                client.submit(dict(action='walk'))
            except RuntimeError as e:
                assert '409' in str(e)
            else:
                raise AssertionError('estop latch bypassed')
            execute('reset', 'IDLE')
            execute('reach', 'UNREACHABLE', frame='world', dx=.32)
            execute('reset', 'IDLE')
            execute('reach', 'SUCCEEDED', frame='world', dx=.18, auto_step=True)
            assert client.state()['stepped']
            execute('reset', 'IDLE')
            execute('walk', 'SUCCEEDED', vx=.2, duration=.45)
            state = client.state()
            assert 0 < state['hz'] < 55 and not s.faults
            print('live', state['hz'], state['p99_ms'], state['control_p99_ms'])
            # Drop H during hand control, check latch and explicit recalibration.
            client.submit(dict(action='reach', side='right', dz=.05))
            tick()
            s.loop.info['valid'] = False
            s.measure()
            try:
                tick()
            except RuntimeError:
                assert client.state()['phase'] == 'FAULT'
            else:
                raise AssertionError('missing H did not latch')
            execute('reset', 'IDLE')
            assert client.state()['valid']
        finally:
            s.close()
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--assets', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if a.assets:
        if not a.out:
            p.error('--out is required with --assets')
        physical(a.assets, a.out)
