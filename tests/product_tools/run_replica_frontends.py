"""Isolated CPU check of two API processes sharing two simulated engine processes.

The IPC harness is test-only. It exercises the installed census and local
Ingress. It does not install an engine extension or simulate a successful
engine pause, cache flush, release or service transition.
"""
import asyncio
from contextlib import suppress
from copy import deepcopy
import json
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_readonly_dp2 import ROOT, CASES, Engines, check, digest, installation, serve
from dcatpfi_tools.b3_control import Ingress
from dcatpfi_tools.service_discovery import discover, final_request, before_stop
from dcatpfi_tools.service_replicas import merge_views


class Inbox:
    """Serialize a simulated engine's read-only requests from independent pipes."""
    def __init__(self, pipes):
        self.live = list(pipes)

    def recv(self):
        while self.live:
            ready = wait(self.live, timeout=120)
            check(ready, 'ENGINE_TIMEOUT')
            self.current = ready[0]
            try:
                item = self.current.recv()
                if item is not None:
                    return item
            except EOFError:
                pass
            self.live.remove(self.current)
            self.current.close()
        return None

    def send(self, answer):
        self.current.send(answer)


def engine_process(engine, pipes):
    serve(engine, Inbox(pipes))


async def admission(gate):
    async def probe():
        async with gate.request():
            return 'admitted'

    task = asyncio.create_task(probe())
    await asyncio.sleep(0)
    if not task.done():
        check(gate.closing and gate.inflight == 0, 'WAIT')
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        return 'waiting'
    try:
        return task.result()
    except RuntimeError as exc:
        check(str(exc) == 'B3_SERVICE_ISOLATED_RESTART_REQUIRED', 'REJECTION')
        return 'isolated'


async def frontend(index, admin, pipes, folder):
    proof = installation()
    core = sys.modules['vllm.v1.engine.core'] = ModuleType('vllm.v1.engine.core')
    core.EngineCoreProc = type('BareEngine', (), {})
    lock = None
    ctl = None
    try:
        while True:
            check(admin.poll(120), 'API_TIMEOUT')
            try:
                cmd, args = admin.recv()
            except EOFError:
                # Simulate a coordinator disconnect. Isolation is imposed by this
                # harness, not by Ingress, and is not product safety evidence.
                if lock is not None:
                    gate.quarantined = True
                    await lock.__aexit__(None, None, None)
                    lock = None
                    outcome = await admission(gate)
                    (folder / ('eof-%d.json' % index)).write_text(json.dumps(dict(
                        pid=os.getpid(), boot=ctl.api_boot, run=run, outcome=outcome,
                        isolated_by_test_harness=True)), encoding='utf8')
                return
            if cmd == 'start':
                profile, port, run, width = args
                check(lock is None and (ctl is None or finished), 'ACTIVE')
                finished = False
                gate = Ingress()
                engine = Engines(width)
                engine.args.port = port
                engine.connections = pipes
                engine.client_count, engine.client_index = 2, index
                app = NS(state=NS(engine_client=engine, args=engine.args), routes=[])
                os.environ.update(DCAT_SERVICE_PROFILE=profile, DCAT_DISCOVERY_RUN_ID=run,
                                  DCAT_DISCOVERY_DIR=str(folder), VLLM_PLUGINS='ascend')
                out, ctl, names = await discover(app)
                check(engine.log == ['identity', 'resolve', 'status'], 'DISCOVERY')
                reply = dict(pid=os.getpid(), wheel=proof['wheel'], names=len(names))
            elif cmd == 'final':
                check(not finished and lock is None, 'ALREADY_FINISHED')
                final_request(out).touch(exist_ok=False)
                await before_stop(out, ctl, names)
                check(engine.log == ['identity', 'resolve', 'status', 'resolve', 'status'], 'RPC')
                finished = True
                reply = list(engine.log)
            elif cmd == 'close':
                check(lock is None, 'DUPLICATE_CLOSE')
                lock = gate.control()
                await lock.__aenter__()
                reply = await admission(gate)
            elif cmd == 'release':
                check(lock is not None, 'NOT_OWNED')
                await lock.__aexit__(None, None, None)
                lock = None
                reply = await admission(gate)
            else:
                check(cmd == 'probe', 'COMMAND')
                reply = await admission(gate)
            admin.send(reply)
    finally:
        if lock is not None:
            gate.quarantined = True
            await lock.__aexit__(None, None, None)
        for end in pipes:
            end.close()
        admin.close()


def api_process(*args):
    asyncio.run(frontend(*args))


def exchange(channels, cmd, args=()):
    for conn in channels:
        conn.send((cmd, args))
    result = []
    for conn in channels:
        check(conn.poll(100), 'NO_ANSWER')
        result.append(conn.recv())
    return result


def rejection(records, code, startup=None):
    try:
        merge_views(records, startup=startup)
    except ValueError as exc:
        check(str(exc) == 'DP2_' + code, str(exc))
        return code
    raise AssertionError('unexpected acceptance ' + code)


def check_negative(launch, final):
    cases = {}
    cases['missing'] = rejection(launch[:1], 'API_COUNT')
    cases['duplicate'] = rejection([launch[0], launch[0]], 'API_IDENTITY')
    cases['mixed'] = rejection([launch[0], final[1]], 'PHASE')
    cases['late_start'] = rejection(final, 'STARTUP_REQUIRED')
    for field, value, reason in (
            ('api_boot', os.urandom(16).hex(), 'STARTUP_DRIFT'),
            ('startup_sha256', '0'*64, 'STARTUP_DRIFT'),
            ('operation', 'f'*64, 'PHASE'), ('phase', None, 'PHASE')):
        bad = deepcopy(final)
        bad[1][field] = value
        cases[field] = rejection(bad, reason, launch)
    return cases


def exercise(channels, folder, result, pids):
    last = None
    cases = []
    for profile, port, width in CASES:
        run = os.urandom(16).hex()
        start = exchange(channels, 'start', (profile, port, run, width))
        check([r['pid'] for r in start] == pids[2:] and
              all(r['wheel'] == result['wheel'] for r in start), 'INSTALLATION')
        dirs = [folder / ('%s-api-%d' % (run, i)) for i in range(2)]
        raw = [d/'discovery-startup.json' for d in dirs]
        launch = [json.loads(p.read_bytes()) for p in raw]
        identity = merge_views(launch)
        check(set(x['pid'] for x in launch[0]['identity']) == set(pids[:2]), 'ENGINE_PIDS')
        check([identity['api_roster'][i]['pid'] for i in range(2)] == pids[2:], 'API_PIDS')
        check(identity['apis'] == [0, 1] and not identity['control_enabled'] and
              identity['width']==width and identity['development_only']==(width==1), 'MODE')
        check(exchange(channels, 'probe') == ['admitted']*2, 'NOT_OPEN')
        exchange(channels[:1], 'close')
        partial = exchange(channels, 'probe')
        check(partial == ['waiting', 'admitted'], 'PARTIAL_CLOSE')
        exchange(channels[1:], 'close')
        closed = exchange(channels, 'probe')
        check(closed == ['waiting']*2, 'GATES')
        check(exchange(channels, 'release') == ['admitted']*2, 'NOT_OPEN')
        calls = exchange(channels, 'final')
        after = [d/'discovery-final.json' for d in dirs]
        final = [json.loads(p.read_bytes()) for p in after]
        joined = merge_views(final[::-1], startup=launch)
        check(joined['boots'] == identity['boots'] and
              joined['operation'] != identity['operation'], 'GENERATION')
        failures = check_negative(launch, final)
        if last:
            failures['service'] = rejection([last[0], launch[1]], 'API_IDENTITY')
        last = launch
        cases.append(dict(profile=profile, port=port, run=run, api_roster=identity['api_roster'],
                          workers=len(identity['boots']), tp=identity['tp'], ep=identity['ep'],
                          development_only=identity['development_only'],
                          recipes=start[0]['names'], api0_closed=partial, both_closed=closed,
                          read_only_calls_by_api=calls, rejected=failures,
                          startup_op=identity['operation'], final_op=joined['operation'],
                          snapshots={p.relative_to(folder).as_posix():digest(p) for p in raw + after}))
    check(exchange(channels, 'close') == ['waiting']*2, 'EOF_PRECONDITION')
    return cases


def run():
    result = installation()
    mp = multiprocessing.get_context('spawn')
    folder = Path(tempfile.mkdtemp(dir=ROOT)).resolve()
    links = [[mp.Pipe() for _ in range(2)] for _ in range(2)]
    commands = [mp.Pipe() for _ in range(2)]
    channels = [pair[0] for pair in commands]
    jobs = [mp.Process(target=engine_process, args=(i, [row[i][0] for row in links]))
            for i in range(2)] + [
        mp.Process(target=api_process, args=(i, commands[i][1], [pair[1] for pair in links[i]], folder))
        for i in range(2)]
    started = []
    try:
        for job in jobs:
            job.start()
            started.append(job)
        for row in links:
            for pair in row:
                for conn in pair:
                    conn.close()
        for _, endpoint in commands:
            endpoint.close()
        pids = [job.pid for job in jobs]
        check(len(set(pids)) == 4, 'PIDS')
        result.update(cases=exercise(channels, folder, result, pids), engine_pids=pids[:2])
    finally:
        for pair in commands:
            for endpoint in pair:
                endpoint.close()
        for job in reversed(started):
            job.join(timeout=125)
    check(all(job.exitcode == 0 for job in jobs), 'CHILD_EXIT')
    eof = [json.loads((folder/('eof-%d.json'%i)).read_bytes()) for i in range(2)]
    for i, item in enumerate(eof):
        case = result['cases'][-1]
        check(item['pid'] == pids[2+i] and item['boot'] == case['api_roster'][i]['boot'] and
              item['run'] == case['run'] and item['outcome']=='isolated', 'EOF')
    result.update(eof=eof, simulated_workers=True, native_scheduler_exercised=False,
                  devices_used=False, controller_enabled=False, qualification_granted=False,
                  fixture_files={name:digest(ROOT/name) for name in
                                 ('run_readonly_dp2.py','run_replica_frontends.py',
                                  'test_service_replicas.py','installed_tp8_21.py')})
    report = folder/'frontends.json'
    report.write_bytes((json.dumps(result,sort_keys=True,indent=2)+'\n').encode())
    print(report.name, folder.name, digest(report))


if __name__ == '__main__':
    run()
