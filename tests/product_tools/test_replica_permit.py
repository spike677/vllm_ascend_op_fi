"""Offline group scope of the existing installed trial reader.

Synthetic boots and CPU tensors only. No service, device, scheduler or live grant.
The legacy single-engine caller continues to require its own TP group.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fault_injection.b3.service_admission import permit
from fault_injection.b3.service_catalogue import PATCH_CAST
from fault_injection.b3.service_profiles import group_members
from test_replica_switch import BLUE, Q, V, Pair, targets


class TrialScope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name).resolve() / 'synthetic-cpu.json'
        env = patch.dict(os.environ, DCAT_SERVICE_TRIAL_FILE=str(self.file))
        env.start()
        self.addCleanup(env.stop)

    def sample(self, groups):
        pair = Pair(groups)
        identity, sites = targets(pair.census, pair.modules)
        boots = {str(r): x['boot'] for r,x in identity.items()}
        targets_by_rank = {str(r): site['witness'] for r,site in sites.items()}
        doc = dict(scope='isolated-development', expires=int(time.time()) + 120,
                   boots=boots, targets={PATCH_CAST: targets_by_rank})
        # No deployment reads this temporary file and no operation is dispatched.
        with self.file.open('xb') as handle:
            handle.write(json.dumps(doc).encode('utf8'))
        if os.name != 'nt':
            self.file.chmod(0o400)
        self.assertEqual(pair.calls, [])
        return identity, sites, boots

    def test_repeated_tp_local_id_is_not_world_identity(self):
        x, sites, boots = self.sample(BLUE)
        self.assertEqual([v['replica']['worker_rank'] for v in x.values()], [0,0])
        self.assertEqual(sorted(x), [0,1])
        self.assertNotEqual(sites[0]['witness'], sites[1]['witness'])
        side = SimpleNamespace(ranks=x[1]['tp'], rank_in_group=0)
        self.assertEqual(group_members(side, 1, 1), [1])
        with self.assertRaisesRegex(ValueError, 'SERVICE_GROUP_MEMBERSHIP'):
            group_members(side, 0, 1)
        with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_TARGET'):
            permit(PATCH_CAST, sites[1]['witness'], 0, (0,1), boots)

    def verify_scope(self, groups):
        identity, sites, boots = self.sample(groups)
        world = groups[0] + groups[1]
        digest = sha256(self.file.read_bytes()).hexdigest()
        for r in world:
            local = identity[r]['tp']
            witness = sites[r]['witness']
            # TP ownership still uses local order. The existing whole-file reader
            # must see the same complete roster at every participant.
            with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_GROUP'):
                permit(PATCH_CAST, witness, r, local, boots)
            self.assertEqual(permit(PATCH_CAST, witness, r, world, boots), digest)
            with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_GROUP'):
                permit(PATCH_CAST, witness, r, world, {**boots, str(world[-1]):'replaced'})
            with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_TARGET'):
                permit(PATCH_CAST, 'another-site', r, world, boots)
        # The file has a set of keys. Only the independent ordered topology
        # validation can establish the actual TP, EP and DP group order.
        self.assertEqual(permit(PATCH_CAST, sites[world[0]]['witness'],
                                world[0], tuple(reversed(world)), boots), digest)
        with patch('fault_injection.b3.service_admission.time.time', return_value=time.time()+3600):
            with self.assertRaisesRegex(ValueError, 'SERVICE_TRIAL_SCOPE'):
                permit(PATCH_CAST, sites[world[0]]['witness'], world[0], world, boots)

    def test_blue_tp1(self):
        self.verify_scope(BLUE)

    def test_q4_tp2(self):
        self.verify_scope(Q)

    def test_v41_tp8(self):
        self.verify_scope(V)
