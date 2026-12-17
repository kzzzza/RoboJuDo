"""UFO P0, simulation only. Start a loopback console or execute a JSON array offline."""
import argparse
import json
import numpy as np
from pathlib import Path
from threading import Thread
from time import monotonic, sleep
import traceback

from run_ufo_tasks import Simulator, _reserve, parse, torch, use_task_mujoco
from robojudo.tasks.p0_fb import FBCommands
from robojudo.tasks.p0_http import console
from robojudo.tasks.p0_protocol import parse_json, validate
from robojudo.tasks.p0_session import Session


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--seconds', type=float, help='optional console wall-time limit')
    p.add_argument('--sequence', type=Path, help='offline JSON array, no HTTP, fail fast')
    p.add_argument('--feedback', choices=('h', 'truth'), default='h')
    p.add_argument('--model', choices=('stable', '192m'), default='stable')
    p.add_argument('--asset-root', type=Path)
    p.add_argument('--fb-bank', type=Path)
    dest = p.add_mutually_exclusive_group()
    dest.add_argument('--out', type=Path)
    dest.add_argument('--output', type=Path)
    x = p.parse_args(argv)
    if not 0 <= x.port <= 65535 or (x.seconds is not None and (x.sequence or not 0 < x.seconds <= 86400)):
        p.error('invalid port or console duration')
    args = ['walk', '--target', '0', '0', '--model', x.model, '--feedback', x.feedback]
    for key in ('asset_root', 'out', 'output'):
        if getattr(x, key) is not None:
            args.extend(['--'+key.replace('_', '-'), str(getattr(x, key))])
    return x, parse(args)


def sequence(s, path):
    commands = parse_json(path.read_text(encoding='utf-8'))
    if not isinstance(commands, list) or not 1 <= len(commands) <= 100:
        raise ValueError('expected 1..100 commands')
    for cmd in commands:
        validate(cmd, s.inbox.names)
    s.publish()
    for cmd in commands:
        seq = s.inbox.submit(cmd)
        while True:
            s.tick()
            result = s.inbox.result(seq)
            if result and result['phase'] not in ('PENDING', 'RUNNING'):
                break
        print(json.dumps(dict(result, errors=s.driver.errors, stepped=s.driver.stepped)), flush=True)
        if result['phase'] not in ('SUCCEEDED', 'STOPPED', 'IDLE'):
            return 1
    return 0


def serve(s, opt):
    s.publish()
    server = console(s.inbox, opt.port)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    print(f'http://127.0.0.1:{server.server_port}/', flush=True)
    start = monotonic()
    try:
        while opt.seconds is None or monotonic()-start < opt.seconds:
            deadline = monotonic()+.02
            try:
                s.tick()
            except Exception:
                if not s.frozen:
                    raise
                traceback.print_exc(file=s.log)
            sleep(max(0., deadline-monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
        if s.driver.phase == 'RUNNING':
            s.driver.end('STOPPED', 'simulation closed')
    return int(s.faults > 0)


def main(argv=None):
    opt, args = options(argv)
    torch.set_num_threads(1)
    out = _reserve(args)
    print(f'Logs: {out.resolve()}', flush=True)
    (out/'request.json').write_text(json.dumps(vars(opt), default=str, indent=2))
    with (out/'control.log').open('x', encoding='utf-8') as log, (out/'telemetry.jsonl').open('x') as trace:
        s = None
        code = 1
        try:
            if args.feedback == 'h':
                use_task_mujoco(require_h=True)
            sim = Simulator(args)
            bank = FBCommands.load(opt.fb_bank, sim.actor.backward_sha256) if opt.fb_bank else None
            s = Session(sim, args, bank, log, trace, live=not opt.sequence)
            code = sequence(s, opt.sequence) if opt.sequence else serve(s, opt)
            return code
        except Exception:
            traceback.print_exc(file=log)
            raise
        finally:
            if s:
                s.close()
                if s.timing:
                    s.p99 = float(np.percentile(s.timing, 99))
                    s.control_p99 = float(np.percentile(s.control_times, 99))
                metrics = dict(config='ufo_p0', policy_version=args.model, feedback=args.feedback,
                    policy_steps=s.steps, faults=s.faults, missed_support_ticks=s.lost,
                    self_contact_samples=s.self_contacts, invalid_h_samples=s.invalid_samples,
                    exit_code=code, last_phase=s.driver.phase, recent_physics_p99_ms=s.p99,
                    recent_control_p99_ms=s.control_p99)
                (out/'control_metrics.json').write_text(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
