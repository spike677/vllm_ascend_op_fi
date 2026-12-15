"""Run real control and bindings in eight spawned CPU processes. No device qualification."""
import asyncio
import multiprocessing
import os
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

if os.name == 'nt' and os.environ.get('DCAT_TORCH_DLL_DIR'):
    _dll = os.add_dll_directory(os.environ['DCAT_TORCH_DLL_DIR'])

from dcatpfi_tools.service_control import Controller
from fault_injection.b3.service_worker import Binding, SqueezeV1, SqueezeV2
from test_service20 import Engine, NAME, OWNER
from test_squeeze_v2_19 import Runner as V2
from test_squeeze_v1_19 import Runner as V1


def serve(rank, pipe):
    while True:
        msg = pipe.recv()
        if not msg:
            return
        stage, payload, trouble = msg
        row = dict(rank=rank, boot='boot-'+str(rank), ok=True)
        if stage == 'identity':
            ep = payload['ep']
            runner = V1() if ep else V2()
            target = runner.layer if ep else runner.proj
            binding = Binding(runner, target, SqueezeV1 if ep else SqueezeV2, runner.ops)
            group = [16, 4, 5, 14, 7, 2, 11, 30]
            row['identity'] = dict(rank=rank, pid=os.getpid(), boot=row['boot'], profile='CPU', tp=group,
                                   software={'sha256': 'cpu'}, capacity=8, prefix=True, eager=True,
                                   method='v1' if ep else 'v2', async_scheduling=True, ep=group[::-1] if ep else None)
        elif stage == 'resolve':
            row['sites'] = {n: dict(site='test',permit='fixture',witness='fixture') for n in payload['names']}
        elif stage == 'step':
            runner.execute_model(Obj(num_scheduled_tokens={'first': 2, 'last': 1}, total_num_scheduled_tokens=3, scheduled_spec_decode_tokens={}))
            row.update(calls=runner.calls)
        elif stage == 'status':
            row.update(binding=binding.key, report=binding.snapshot(), trace=None)
        elif trouble == 'reject' and stage == 'applied' and rank == 5:
            row.update(ok=False, error='REJECT')
        else:
            result = binding.step(stage, payload['stamp'], payload['name'])
            row.update(**payload['stamp'], stage=stage, synchronized=True, active_readers=0,
                       pending_streams=0, pending_outputs=0, async_scheduling=True, local_cache_isolated=True,
                       **result)
            if trouble == 'unknown' and rank == 4:
                row.pop('active_readers')
        pipe.send(row)


class Pool(Engine):
    def __init__(self):
        super().__init__()
        self.vllm_config.parallel_config.tensor_parallel_size = 8
        self.links, self.jobs = [], []
        self.trouble = None
        ctx = multiprocessing.get_context('spawn')
        for rank in (2, 4, 5, 7, 11, 14, 16, 30):
            link, child = ctx.Pipe()
            job = ctx.Process(target=serve, args=(rank, child))
            job.start()
            child.close()
            self.jobs.append(job)
            self.links.append(link)

    async def collective_rpc(self, method, args, timeout):
        stage, payload = args
        for p in self.links:
            p.send((stage, dict(payload, ep=self.ep), self.trouble))
        rows = []
        for p in self.links:
            if not p.poll(40):
                raise TimeoutError('CPU_RANK')
            rows.append(p.recv())
        if stage == 'applied' and self.trouble == 'timeout':
            raise asyncio.TimeoutError()
        if stage == 'drained' and self.trouble == 'missing':
            return rows[:-1]
        return rows

    def finish(self):
        for p in self.links:
            p.send(None)
        for job in self.jobs:
            job.join(12)
            if job.exitcode != 0:
                raise RuntimeError('RANK_EXIT')


class Groups(unittest.TestCase):
    def test_groups(self):
        # Each error case has a fresh simulated deployment. Quarantine cannot
        # be lifted by cleaning a different instance.
        p = Pool()
        try:
            with patch('dcatpfi_tools.service_control.software', return_value={'sha256': 'cpu'}):
                for ep in (False, True):
                    for error in (None, 'reject', 'missing', 'unknown', 'timeout'):
                        with self.subTest(ep=ep, error=error):
                            asyncio.run(self.exercise(p, ep, error))
        finally:
            p.finish()

    async def exercise(self, p, ep, error):
        p.ep, p.trouble = ep, error
        p._dcat_pause, p.paused, p.reject_new_requests = None, False, False
        ctl = Controller(p)
        await ctl.start()
        self.assertEqual(len({x['pid'] for x in ctl.identity}), 8)
        r = await ctl.command('enable', {'owner': OWNER, 'name': NAME})
        if error:
            self.assertEqual(r['exit_code'], 4 if error == 'reject' else 5)
            self.assertEqual(p.paused, error != 'reject')
            return
        self.assertEqual(r['exit_code'], 0)
        for _ in range(2):
            await p.collective_rpc(None, ('step', {}), 30)
        status = await ctl.command('status', {})
        self.assertEqual([x['value']['report']['attempts']['hits'] for x in status['ranks']], [2]*8)
        closed = await ctl.command('clean', {'expected': ctl.current})
        self.assertEqual(closed['exit_code'], 0)
        self.assertTrue(all(x['idle_audit'] and x['bytes_verified'] for x in closed['ranks']))
        self.assertFalse(p.paused)


if __name__ == '__main__':
    unittest.main()
