"""Device-free checks for the exact lab IPC reservation and read-only cold launcher."""
from types import SimpleNamespace
import unittest

import replica_cold as driver
from replica_resources import GIB, SIZE, attest, private_shm


class ReplicaCold(unittest.TestCase):
    def test_capacity(self):
        def stat(total, free):
            return SimpleNamespace(f_frsize=4096, f_blocks=total//4096, f_bavail=free//4096)
        self.assertEqual(attest(stat(SIZE, 24*GIB))['shared_ple'], 20480458752)
        for s in [stat(8*GIB, 8*GIB), stat(SIZE, 18*GIB), stat(191*GIB, 100*GIB)]:
            with self.assertRaisesRegex(ValueError, 'CAPACITY'):
                attest(s)

    def test_docker_arguments(self):
        args = ['docker','run','--memory','256g','--shm-size','8g','--ulimit','core=0']
        saved = args.copy()
        self.assertEqual(private_shm(args, 'q4'), 32*GIB)
        self.assertEqual(args[5], '32g')
        self.assertEqual(args[:5]+args[6:], saved[:5]+saved[6:])
        for other in [[], args, saved+['--shm-size','8g'], saved+['--shm-size=1g'],
                      saved+['--ipc=host'], saved+['--ipc','host'], saved+['-v','/dev/shm:/dev/shm']]:
            before = other.copy()
            with self.assertRaisesRegex(ValueError, 'IPC_'):
                private_shm(other, 'q4')
            self.assertEqual(other,before)
        with self.assertRaisesRegex(ValueError, 'SCOPE'):
            private_shm(saved,'v41')

    def test_same_business_settings(self):
        cmd = driver.COMMAND
        self.assertEqual(cmd[:3], ['vllm', 'serve', '/model'])
        for key,value in [('host','127.0.0.1'), ('port','19729'), ('shutdown-timeout','40'), ('data-parallel-size','2'),
                          ('tensor-parallel-size','1'), ('data-parallel-size-local','2'),
                          ('worker-extension-cls',driver.trial.WORKER),('middleware',driver.trial.MIDDLEWARE),
                          ('max-num-seqs','8'),('max-model-len','8192'),('max-num-batched-tokens','8192')]:
            self.assertEqual(cmd.count('--'+key), 1)
            self.assertEqual(cmd[cmd.index('--'+key)+1], value)
        for flag in ['--enable-expert-parallel','--enforce-eager','--enable-prefix-caching','--async-scheduling']:
            self.assertIn(flag,cmd)
        self.assertNotIn('dcatpfi_service',' '.join(cmd))

class ObservedGroups(unittest.TestCase):
    @staticmethod
    def logs():
        lines = []
        for i in (1,0):
            lines.append(f'world_size=2 rank={i} local_rank=0 distributed_init_method=tcp://127.0.0.1:12345 backend=hccl')
            lines.append(f'rank {i} in world size 2 is assigned as DP rank {i}, PP rank 0, '
                         f'PCP rank 0, TP rank 0, ETP rank 0, EP rank {i}, EPLB rank N/A')
            lines.append(f'[EP Rank {i}/2] Local/global number of experts: 128/256. '
                         'Experts local to global index map: '+
                         ', '.join(f'{k}->{(1-i)*128+k}' for k in range(128)))
        return '\n'.join(lines)

    def test_actual_placement(self):
        from replica_archive import engine_map
        info = engine_map(self.logs())
        self.assertEqual(info['experts_by_ep']['0'][0],128)
        self.assertFalse(info['tp_sum'] or info['dispatch_proven'])
        self.assertEqual(info['local_ranks'], {'0':0,'1':0})

    def test_missing_or_aliased(self):
        from replica_archive import engine_map
        s = self.logs()
        for bad in [s.splitlines()[0],s.replace('127->255','127->127'),
                    s.replace('0->128','1->128'),s.replace('backend=hccl','backend=gloo'),
                    s.replace(':12345',':54321',1),s.replace('DP rank 1','DP rank 0'),
                    s.replace('EP rank 1','EP rank 0')]:
            with self.assertRaisesRegex(ValueError,'COLD_'):
                engine_map(bad)

class RequestCounters(unittest.TestCase):
    def counter(self, a, b):
        return ['vllm:request_success_total{engine="%d",finished_reason="length",model_name="acceptance"} %d.0'
                % (i,n) for i,n in enumerate((a,b))]

    def test_partial_load_is_not_expert_consumption(self):
        from replica_archive import load_split
        split = load_split([1,2,3],[self.counter(*x) for x in [(0,0),(0,1),(1,2),(3,3)]])
        self.assertEqual(split['completed_by_wave'], [[0,1],[1,1],[2,1]])
        self.assertFalse(split['actual_batch_proven'] or split['remote_expert_consumption_proven'])

    def test_missing_reset_or_delayed_metric(self):
        from replica_archive import load_split
        b = self.counter(1,2)
        for sample in [b[1:], b+b, [], self.counter(0,4), self.counter(2,3),
                       [r.replace('acceptance','foreign') for r in b]]:
            self.assertEqual(load_split([1],[b,sample])['completed_by_wave'], [None])

class ExitReview(unittest.TestCase):
    def test_released_container_cannot_prove_normal_exit(self):
        from replica_archive import shutdown
        facts = shutdown(
            'Waiting up to 0 seconds for processes to exit\n'
            'force killing remaining process EngineCore_DP1 pid 90\n'
            'force killing sub process VLLM::Worker_DP1_EP1 pid 101\n'
            'resource_tracker: There appear to be 4 leaked shared_memory objects to clean up at shutdown')
        self.assertEqual(facts['grace_seconds'], [0])
        self.assertEqual([p['pid'] for p in facts['forced']], [90,101])
        self.assertEqual(facts['resource_warnings'],[dict(count=4,kind='shared_memory')])
        self.assertFalse(facts['clean_shutdown_proven'])
        self.assertFalse(shutdown('')['clean_shutdown_proven'])

    def test_worker_timeout_distinct_from_manager_timeout(self):
        from replica_archive import shutdown
        result = shutdown(
            'Waiting up to 40 seconds for processes to exit\n'
            '(EngineCore_DP1 pid=117) INFO [shutdown] EngineCore: request processing complete; '
            'starting resource teardown\n'
            '(EngineCore_DP1 pid=117) WARNING [shutdown] Executor: workers still running '
            'after grace period; sending SIGTERM count=1')
        self.assertEqual(result['forced'], [])
        self.assertEqual(result['drained_engines'], [1])
        self.assertEqual(result['worker_signals'], [dict(engine=1,pid=117,signal='SIGTERM',count=1)])
        self.assertFalse(result['clean_shutdown_proven'])

class ChildBudget(unittest.TestCase):
    def test_original_process_and_explicit_conflict(self):
        import os
        from unittest.mock import patch
        key='VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS'
        with patch.object(driver,'EP','q4-dp2-tp1-ep2'), patch.dict(os.environ,{},clear=True):
            self.assertEqual(driver.child_env()[key],'22')
            self.assertNotIn(key,os.environ)
            os.environ[key]='5'
            with self.assertRaisesRegex(ValueError,'WORKER_EXIT_BUDGET'):
                driver.child_env()
            self.assertEqual(os.environ[key],'5')
        with patch.object(driver,'EP',None), patch.dict(os.environ,{},clear=True):
            self.assertNotIn(key,driver.child_env())

class ExitBudget(unittest.TestCase):
    def test_v1_snapshot_profiles_use_the_configured_worker_timeout(self):
        from replica_resources import snapshot_exit
        for entry in ('v41-snapshots','v41-shared-snapshots'):
            profile=dict(protocol=entry,model='v41')
            self.assertEqual(snapshot_exit(profile, True, '22'), {'worker_timeout':'22'})
            for override in (None, 22, '0', '40'):
                with self.assertRaisesRegex(ValueError,'V41_SNAPSHOT_EXIT_PROFILE'):
                    snapshot_exit(profile, True, override)
            with self.assertRaisesRegex(ValueError,'V41_SNAPSHOT_EXIT_PROFILE'):
                snapshot_exit(profile, False, '22')
        for protocol in ('v41-batched-queries','qsa-snapshots','q4-dp-persistent'):
            self.assertEqual(snapshot_exit(dict(protocol=protocol),protocol.startswith('v41'),None), {})

    def test_worker_budget_is_distinct_and_bound(self):
        from replica_archive import exit_budget
        original = dict(argv=['vllm', 'serve', '--shutdown-timeout', '40'], worker_timeout='22')
        self.assertEqual(exit_budget(original, original, 22), dict(worker_seconds=22, service_seconds=40))
        for altered in (dict(original, worker_timeout=22), dict(original, worker_timeout='5'),
                        dict(original, worker_timeout=None), dict(original, argv=['--shutdown-timeout']),
                        dict(original, argv=original['argv'] * 2)):
            with self.assertRaisesRegex(ValueError, 'COLD_EXIT_'):
                exit_budget(original, altered, 22)
            with self.assertRaisesRegex(ValueError, 'COLD_EXIT_'):
                exit_budget(altered, altered, 22)

class GracefulShutdown(unittest.TestCase):
    def test_both_workers_and_ple_releases_are_required(self):
        from replica_archive import shutdown
        rows = [
            f'(EngineCore_DP{i} pid=1) [shutdown] EngineCore: request processing complete; '
            f'starting resource teardown\n'
            f'(ApiServer_{i} pid=2) [shutdown] API server: engine client stopped\n'
            f'(Worker_DP{i}_EP{i} pid=3) PLE registered host table released\n'
            f'(EngineCore_DP{i} pid=1) [shutdown] Executor: all workers exited gracefully\n'
            for i in (0, 1)]
        full = ''.join(rows)
        self.assertTrue(shutdown(full)['paired_teardown_observed'])
        for bad in (rows[1], rows[0]*2, full.replace('DP1_EP1','DP0_EP0'),
                    full + 'force killing remaining process EngineCore_DP0 pid 40'):
            self.assertFalse(shutdown(bad)['paired_teardown_observed'])

    def test_one_direct_client_requires_two_complete_cores(self):
        from replica_archive import single_api_shutdown
        scope=dict(apis=[0],api_count=1,api_roster={0:dict(pid=13)})
        def review(log):
            return single_api_shutdown(log,scope,dict(service_seconds=40))
        prefix='(APIServer pid=13) INFO [shutdown] '
        core=''.join(
            f'(EngineCore_DP{i} pid=2) [shutdown] EngineCore: start mode=drain timeout=40s\n'
            f'(EngineCore_DP{i} pid=2) [shutdown] EngineCore: request processing complete; starting resource teardown\n'
            f'(Worker_DP{i}_EP{i} pid=3) PLE registered host table released\n'
            f'(EngineCore_DP{i} pid=2) [shutdown] Executor: all workers exited gracefully\n'
            for i in (0,1))
        full=('INFO: Started server process [13]\n'
              +prefix+'API server: stopping engine client mode=drain timeout=40s\n'
              +prefix+'MPClient: start timeout=40s\n'+core+prefix+'MPClient: engine manager stopped\n'
              +prefix+'MPClient: complete\n'+prefix+'API server: engine client stopped\n'
              +'INFO: Application shutdown complete.\n')
        self.assertTrue(review(full)['paired_teardown_observed'])
        self.assertFalse(review(full)['clean_shutdown_proven'])
        for bad in (full.replace('pid=13','pid=33',1),full.replace('timeout=40s','timeout=5s',1),
                    full.replace('DP1_EP1','DP0_EP0'),full.replace('EngineCore_DP1','EngineCore_DP0'),
                    full.replace('MPClient: complete','stalled'),full.replace('mode=drain','mode=abort'),
                    full+prefix+'API server: engine client stopped\n',full.replace('process [13]','process [2]'),
                    full+'(ApiServer_1 pid=2) [shutdown] API server: engine client stopped\n',
                    full+'resource_tracker: There appear to be 4 leaked shared_memory objects',
                    full+'force killing remaining process EngineCore_DP0 pid 40'):
            self.assertFalse(review(bad)['paired_teardown_observed'],bad)
        scope['api_count']=2
        with self.assertRaisesRegex(ValueError,'SINGLE_API_ROSTER'):
            review(full)
