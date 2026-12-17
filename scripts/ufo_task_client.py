"""Small standard-library client for a local UFO P0 simulation. No hardware transport."""
import argparse
from http.client import HTTPConnection
import json
from time import monotonic, sleep


class UFOClient:
    def __init__(self, port=8765):
        self.port = port

    def _request(self, path, body=None, token=None):
        conn = HTTPConnection('127.0.0.1', self.port, timeout=3)
        try:
            if body is None:
                conn.request('GET', path)
            else:
                conn.request('POST', path, json.dumps(body, allow_nan=False),
                             {'Content-Type': 'application/json', 'X-Control-Token': token})
            reply = conn.getresponse()
            result = json.loads(reply.read())
            if reply.status not in (200, 202):
                raise RuntimeError(f"HTTP {reply.status}: {result['error']}")
            return result
        finally:
            conn.close()

    def state(self):
        row = self._request('/api/state')
        row.pop('token')
        return row

    def submit(self, command):
        if not isinstance(command, dict):
            raise ValueError('expected a command object')
        token = self._request('/api/state')['token']
        return self._request('/api/command', command, token)['id']

    def result(self, seq):
        return self._request('/api/result?id='+str(int(seq)))

    def wait(self, seq, timeout=18.):
        deadline = monotonic()+timeout
        while monotonic() < deadline:
            row = self.result(seq)
            if row['phase'] not in ('PENDING', 'RUNNING'):
                return row
            sleep(.08)
        raise TimeoutError(f'No result for {seq}, inspect state before sending another command')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('command', nargs='?', type=json.loads, help='one JSON object, omit to read state')
    args = parser.parse_args()
    client = UFOClient(args.port)
    if args.command is None:
        print(json.dumps(client.state(), ensure_ascii=False))
    else:
        task = client.submit(args.command)
        print(json.dumps({'id': task}), flush=True)
        result = client.wait(task)
        print(json.dumps(result))
        expected = {'reset':'IDLE', 'estop':'STOPPED', 'stop':'STOPPED'}.get(args.command['action'], 'SUCCEEDED')
        raise SystemExit(int(result['phase'] != expected or 'superseded' in result['detail']))
