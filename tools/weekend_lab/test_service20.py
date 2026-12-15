"""Run the installed control path on two CPU workers and actual D032 kernels."""
import asyncio
from types import SimpleNamespace as Obj
import unittest

from test_squeeze_v2_19 import Runner
from dcatpfi_tools.b3_cli import execute, parse
from dcatpfi_tools.service_control import Controller
from dcatpfi_tools.service_engine import service_boundary
from fault_injection.b3.service_worker import Binding, SqueezeV2


NAME = 'b3.row10.batch_scale_crowding'
OWNER = 'dcat-' + '2'*32


class Engine:
    paused = False
    reject_new_requests = False
    reject = hang = missing = foreign = broken = False
    resets = resumes = 0

    def __init__(self):
        self.engine_core = self
        self.vllm_config = Obj(parallel_config=Obj(tensor_parallel_size=2))
        self.batch_queue = []
        self.workers = []
        for _ in range(2):
            r = Runner()
            self.workers.append(Binding(r, r.proj, SqueezeV2, r.ops, measure=True))
        self.pool = Obj(cached_block_hash_to_block=Obj(_cache={1: 2}, _dup_ids={}),
                        cached_block_hashes_by_block={}, num_gpu_blocks=7, get_num_free_blocks=lambda: 6)
        self.scheduler = Obj(kv_cache_manager=Obj(block_pool=self.pool), requests={},
                             get_request_counts=lambda: (0, 0))

    def is_scheduler_paused(self):
        return self.paused

    def has_work(self):
        return bool(self.batch_queue)

    def get_num_unfinished_requests(self):
        return 0

    def resume_scheduler(self):
        self.paused = self.reject_new_requests = False
        self.resumes += 1

    def pause_generation(self, mode, clear_cache):
        if mode != 'wait' or clear_cache:
            raise ValueError()
        self.paused = self.reject_new_requests = True

    async def reset_prefix_cache(self, reset_running_requests, reset_connector):
        if not reset_connector and not reset_running_requests and not self.broken:
            self.pool.cached_block_hash_to_block._cache.clear()
        self.resets += 1
        return True

    async def call_utility_async(self, method, *args):
        if method != 'dcat_service_boundary':
            raise RuntimeError()
        return service_boundary(self, *args)

    async def collective_rpc(self, method, args, timeout):
        stage, data = args
        rows = []
        for rank, binding in enumerate(self.workers):
            item = dict(rank=rank, boot=str(rank), ok=True)
            if stage == 'resolve':
                item['sites'] = {n: (dict(reason='wrong geometry') if rank == 1 and
                                    n == getattr(self, 'unavailable', None) else dict(site='qkv_proj',permit='fixture',witness='fixture'))
                                 for n in data['names']}
            elif stage == 'status':
                item.update(binding=binding.key, report=binding.snapshot(), trace=None)
            elif rank == 1 and stage == 'applied' and self.reject:
                item.update(ok=False, error='RANK_REFUSED')
            else:
                if rank == 1 and stage == 'applied' and self.hang:
                    await asyncio.sleep(2)
                state = binding.step(stage, data['stamp'], data['name'])
                item.update(**state, **data['stamp'], stage=stage, synchronized=True, active_readers=0,
                            pending_streams=0, pending_outputs=0, async_scheduling=True, local_cache_isolated=True)
            rows.append(item)
        return rows[:1] if self.missing and stage != 'resolve' else rows


class Controls(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = Engine()
        self.control = c = Controller(self.engine, timeout=1)
        c.members = (0, 1)
        c.boots = {'0': '0', '1': '1'}
        c.identity = [dict(rank=i, software={'sha256': 'cpu'}) for i in c.members]
        c.prefix = True

    async def enable(self):
        return await self.control.command('enable', dict(name=NAME, owner=OWNER))

    async def clean(self):
        return await self.control.command('clean', dict(expected=self.control.current))

    async def test_failure_accounting_by_event(self):
        self.assertEqual((await self.enable())['exit_code'],0)
        runner=self.engine.workers[0].runner
        batch=Obj(num_scheduled_tokens={'a':2,'b':1})
        runner.fail=True
        with self.assertRaisesRegex(RuntimeError,'NATIVE'):
            runner.execute_model(batch)
        first=await self.control.command('status',{})
        self.assertEqual(runner.calls,1)
        self.assertEqual([x['value']['targets'][0]['failed'] for x in first['ranks']],[1,0])
        runner.fail=False
        runner.execute_model(batch,invalid=True)
        second=await self.control.command('status',{})
        row=second['ranks'][0]['value']
        self.assertEqual(runner.calls,2)
        self.assertEqual(row['report']['attempts']['failed'],1)
        self.assertEqual(row['report']['rejected'],1)
        self.assertEqual(row['targets'][0]['failed'],2)
        self.assertEqual((await self.control.command('status',{}))['ranks'],second['ranks'])
        self.assertEqual((await self.clean())['exit_code'],0)

    async def test_persistent_reopen(self):
        c = self.control
        for i in range(2):
            self.assertEqual((await self.enable())['exit_code'], 0)
            self.assertEqual((await self.enable())['exit_code'], 4)
            for b in self.engine.workers:
                for batch in (1, 2, 8, 2):
                    b.runner.execute_model(Obj(num_scheduled_tokens={str(j): j+1 for j in range(batch)}))
            result = await c.command('status', {})
            for row in result['ranks']:
                value = row['value']
                self.assertEqual(value['report']['attempts']['hits'], 3)
                self.assertEqual(value['report']['attempts']['consumed'], 4)
            self.assertEqual((await self.clean())['exit_code'], 0)
            for b in self.engine.workers:
                self.assertTrue(b.audit()['idle_audit'])
        self.assertEqual(self.engine.resets, 4)
        self.assertEqual(self.engine.resumes, 4)

    async def test_lazy_failure_is_local(self):
        c = self.control
        self.engine.unavailable = NAME
        other = 'b3.row10.scale_overestimate'
        items = (await c.command('list', {}))['ranks'][0]['value']['recipes']
        self.assertFalse(items[NAME]['supported'])
        self.assertTrue(items[other]['supported'])
        self.assertEqual((await self.enable())['exit_code'], 4)
        self.assertFalse(self.engine.paused or c.gate.quarantined)
        self.assertEqual((await c.command('enable', dict(name=other, owner=OWNER)))['exit_code'], 0)
        self.assertEqual((await self.clean())['exit_code'], 0)

    async def test_single_refusal_rolls_back(self):
        self.engine.reject = True
        r = await self.enable()
        self.assertEqual(r['exit_code'], 4)
        self.assertTrue(r['recovery_proven'])
        self.assertFalse(self.engine.paused)
        self.assertTrue(all(b.live is None for b in self.engine.workers))
        self.engine.reject = False
        self.assertEqual((await self.enable())['exit_code'], 0)
        self.assertEqual((await self.clean())['exit_code'], 0)

    async def test_foreign_pause(self):
        self.engine.paused = True
        self.assertEqual((await self.enable())['exit_code'], 4)
        self.assertEqual(self.engine.resumes, 0)

    async def test_drain(self):
        c = self.control
        async with c.gate.request():
            launch = asyncio.create_task(self.enable())
            while not c.gate.closing:
                await asyncio.sleep(0)
            self.assertFalse(self.engine.paused)
        self.assertEqual((await launch)['evidence']['started_inflight'], 1)
        self.assertEqual((await self.clean())['exit_code'], 0)

    async def test_pre_pause_timeout(self):
        c = self.control
        c.timeout = .02
        async with c.gate.request():
            self.assertEqual((await self.enable())['exit_code'], 4)
        self.assertFalse(c.gate.closing or c.gate.quarantined or self.engine.paused)

    async def test_old_clean(self):
        await self.enable()
        old = self.control.current
        await self.clean()
        await self.enable()
        r = await self.control.command('clean', dict(expected=old))
        self.assertEqual(r['exit_code'], 4)
        self.assertEqual((await self.clean())['exit_code'], 0)

    async def test_missing_rank(self):
        self.engine.missing = True
        await self.assert_isolated()

    async def test_uncertain_timeout(self):
        self.control.timeout = .04
        self.engine.hang = True
        await self.assert_isolated()

    async def test_residual_prefix(self):
        self.engine.broken = True
        await self.assert_isolated()

    async def assert_isolated(self):
        self.assertEqual((await self.enable())['exit_code'], 5)
        self.assertTrue(self.control.gate.quarantined and self.engine.paused)
        self.assertEqual(self.engine.resumes, 0)
        with self.assertRaises(RuntimeError):
            async with self.control.gate.request():
                self.fail()

    async def test_cli_handoff(self):
        await self.enable()
        info = await self.control.command('status', {})
        args = parse(['clean '+NAME])
        handoff = execute(args, lambda a, p: info if a == 'status' else p)
        self.assertEqual(handoff, dict(expected=self.control.current))
        self.assertEqual((await self.control.command('clean', handoff))['exit_code'], 0)
