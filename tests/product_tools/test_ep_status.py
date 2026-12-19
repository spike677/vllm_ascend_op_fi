"""A DP status read may straddle an idle step. Never retry a transition."""
import os
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from dcatpfi_tools.service_dedicated import PairedControl
from dcatpfi_tools.service_dedicated_worker import scope
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_binding import EP_ALL, EP_INPUTS, EP_SHARED


class Status(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        c = self.control = object.__new__(PairedControl)
        c.d = SimpleNamespace(rpc=AsyncMock())
        c.members = (0,1)
        c.owners = SimpleNamespace(boots=('first','second'))
        c.held = [dict(operation='op',unmodified=dict(ticket=i)) for i in c.members]
        c.service = 'run'
        c.current = dict(key=['run','owner',4,EP_INPUTS[0]])
        c.layout = SimpleNamespace(identity='layout')
        c.ep_temporary = True
        c._ep_samples = []

    def replies(self, left, right):
        c = self.control
        rows = []
        for i,n in enumerate((left,right)):
            report = dict(steps=n,completed_steps=n,records=[dict(step=j+1) for j in range(n)],
                          placement=c.layout.identity,pins=3,ticket=i,open_step=False,idle=False,
                          epoch=fingerprint([c.current['key'],'op',c.layout.identity]),
                          rejected=0,pending_join=True,recovery_required=False,first_failure=None,
                          attempts=dict(failed=0))
            rows.append(dict(report=report,rank=i,engine=i,stage='status',synchronized=True,
                             run=c.service,boot=c.owners.boots[i],binding=list(c.current['key']),ok=True))
        return rows

    async def test_complete_prefix_is_read_only(self):
        c = self.control
        before = self.replies(15,16)
        after = self.replies(16,16)
        saved = deepcopy(before)
        c.d.rpc.return_value = after
        self.assertIs(await c._sample_ep(before),after)
        c.d.rpc.assert_awaited_once_with('status')
        self.assertEqual(before,saved)
        self.assertEqual(c._ep_samples,[[15,16],[16,16]])

    async def test_no_resampling_on_equal_counts_or_error(self):
        c = self.control
        await c._sample_ep(self.replies(6,6))
        for change in (dict(first_failure='stale'),dict(rejected=1),dict(recovery_required=True),
                       dict(attempts=dict(failed=1))):
            rows = self.replies(6,7)
            rows[0]['report'].update(change)
            self.assertIs(await c._sample_ep(rows),rows)
        c.d.rpc.assert_not_called()

    async def test_ep4_one_api_four_workers_in_two_ordered_engines(self):
        c=self.control
        c.members=(11,5,4,12)
        c.ep_routing=True
        c.owners=SimpleNamespace(tp=((11,5),(4,12)),boots=('one','two','three','four'))
        c.held=[dict(operation='op',unmodified=dict(ticket=r)) for r in c.members]
        rows=self.replies(3,3)*2
        for i,rank in enumerate(c.members):
            row=rows[i]=deepcopy(rows[i])
            row.update(rank=rank,engine=i//2,boot=c.owners.boots[i])
            row['report']['ticket']=rank
        self.assertIs(await c._sample_ep(rows),rows)
        rows[2]['engine']=0
        with self.assertRaisesRegex(ValueError,'EP_STATUS_OWNER'):
            await c._sample_ep(rows)
        c.d.rpc.assert_not_called()

    async def test_zero_or_two_extra_reads_at_most(self):
        c = self.control
        with self.assertRaisesRegex(ValueError,'EP_STATUS_SKEW'):
            await c._sample_ep(self.replies(4,6))
        c.d.rpc.assert_not_called()
        c.d.rpc.side_effect=[self.replies(17,16),self.replies(17,18)]
        with self.assertRaisesRegex(ValueError,'EP_STATUS_SKEW'):
            await c._sample_ep(self.replies(15,16))
        self.assertEqual(c.d.rpc.await_count,2)
        self.assertTrue(all(v.args==('status',) for v in c.d.rpc.await_args_list))

    async def test_restart_wrong_rank_generation_loss_or_changed_history(self):
        c = self.control
        for change in (dict(boot='late'),dict(rank=0),dict(engine=0),dict(synchronized=False),
                       dict(run='foreign'),dict(binding=['other']),dict(ok=False)):
            after = self.replies(16,16)
            after[1].update(change)
            c.d.rpc.return_value = after
            with self.assertRaisesRegex(ValueError,'EP_STATUS_OWNER'):
                await c._sample_ep(self.replies(15,16))
        for change in (dict(open_step=True),dict(ticket=77),dict(epoch='stale'),
                       dict(completed_steps=6),dict(pins=2),dict(placement='other'),
                       dict(records=[dict(step=1)]*16)):
            after = self.replies(16,16)
            after[1]['report'].update(change)
            c.d.rpc.return_value = after
            with self.assertRaisesRegex(ValueError,'EP_STATUS'):
                await c._sample_ep(self.replies(15,16))
        for after in (self.replies(14,14), self.replies(16,16)[:1]):
            c.d.rpc.return_value = after
            with self.assertRaisesRegex(ValueError,'EP_STATUS'):
                await c._sample_ep(self.replies(15,16))

    async def test_switch_phase_never_reissues(self):
        c = self.control
        c._ep_samples = None
        c.d.rpc.return_value = self.replies(15,16)
        with patch.object(c,'join_ep') as join:
            await c.rpc('status')
            join.assert_called_once()
        c.d.rpc.assert_awaited_once_with('status')

    def test_exclusive_contracts(self):
        with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x1',
                        DCAT_DEDICATED_TASK='q4-ep-all'):
            self.assertEqual(scope(),EP_ALL)
            self.assertEqual(EP_ALL,EP_INPUTS+EP_SHARED)
            self.assertEqual(len(set(EP_ALL)),7)
            os.environ['DCAT_DEDICATED_DP']='other'
            with self.assertRaises(ValueError):
                scope()
