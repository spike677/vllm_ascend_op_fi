"""Qwen4 DP2 x TP1 development census, with no authority to switch engines."""
import os
import unittest
from unittest.mock import patch

from dcatpfi_tools import service_discovery as view
from dcatpfi_tools.service_control import Controller
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views, layout
from fault_injection.b3 import service_worker as worker
from fault_injection.b3.service_catalogue import VOCAB_NAME, ORDER_NAME, NONFINITE_NAME, RANGE_NAME
from replica_cycle import cycle
from replica_routes import Domain, tp_routes
from test_replica_cycle import sample
from test_replica_frontends import dual
from test_service_replicas import MockCore, parallel


TP = ((15,), (19,))


@patch.dict(os.environ, DCAT_SERVICE_PROFILE='q4', DCAT_DISCOVERY_RUN_ID='b'*32)
class Development(unittest.IsolatedAsyncioTestCase):
    async def test_singleton_tp_and_remote_expert_group(self):
        engine = MockCore(1)
        with patch.object(worker, 'software', return_value={'sha256':'digest'}):
            view.validate(engine.args)
            ctl = ReplicaDiscovery(engine, engine.args)
            await ctl.start()
            snap = await view.snapshot(ctl, ['projection'], phase='startup')
            merged = merge_views([snap])
        self.assertTrue(merged['development_only'])
        self.assertEqual(merged['tp'], {0:[7], 1:[11]})
        self.assertEqual(merged['ep'], [11,7])
        self.assertEqual([x['replica']['worker_rank'] for x in snap['identity']], [0,0])
        self.assertEqual(engine.log, ['identity','resolve','status'])
        self.assertFalse(merged['control_enabled'] or merged['qualification_granted'])
        with self.assertRaisesRegex(RuntimeError, 'MULTIPLE_ENGINES'):
            Controller(engine)

    def test_no_unreviewed_stack_or_boolean_width(self):
        for model, width in [('v41',1), ('q4',True), ('q4',1.0), ('q4',4)]:
            os.environ['DCAT_SERVICE_PROFILE'] = model
            with self.assertRaisesRegex(ValueError, '^DP2_UNREVIEWED_GROUP$'):
                layout(parallel(width,0))
            with self.assertRaisesRegex(ValueError, '^READ_ONLY_FRONTEND_OR_GROUP$'):
                view.validate(MockCore(width).args)
        with self.assertRaisesRegex(ValueError,'TOPOLOGY'):
            Domain('launch',1,TP,(19,15),(),'AllGather','v41')

    def test_vocabulary_and_sum_cannot_use_dp_peers(self):
        names = [VOCAB_NAME, ORDER_NAME, NONFINITE_NAME, RANGE_NAME]
        identity = dict(replica={},tp=[15],ep=[19,15],profile='q4')
        with patch.object(worker,'candidate',side_effect=AssertionError('unexpected lookup')):
            result = worker.resolve_sites(None,None,names,identity,{})
        self.assertEqual(result, {n:dict(candidate_only=False,reason='TP1_NO_VOCABULARY_GATHER')
                                  for n in names})
        with self.assertRaisesRegex(ValueError, 'TP_SUM_REQUIRES_MULTIPLE_MEMBERS'):
            tp_routes('launch',TP,[])

    def test_both_engines_and_explicit_development_scope(self):
        for action, status in [('enable','applied'),('enable','rolled_back'),('disable','applied')]:
            args = dual(sample(TP,action,status),status)
            out = cycle(*args,outcome=status)
            self.assertEqual((out['workers'],out['engines'],out['apis']), (2,2,2))
            self.assertFalse(out['qualification_granted'] or out['resume_allowed'])
            args[1].pop('development_only')
            with self.assertRaisesRegex(ValueError,'DEVELOPMENT_SCOPE'):
                cycle(*args,outcome=status)
            args[1]['development_only'] = True
            args[3]['drained'].pop()
            with self.assertRaises(ValueError):
                cycle(*args,outcome=status)
