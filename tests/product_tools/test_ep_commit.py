"""Four real CPU owner transactions, with only framework dispatch simulated."""
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import json
import sys
import unittest

import test_ep_column_call as column
from dcatpfi_tools.service_ep_commit import ColumnCommit
from dcatpfi_tools.service_ep_gather_step import ColumnReaders
from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3.service_expert_domain import W4_CODE


def wire(x):
    return json.loads(json.dumps(x, allow_nan=False))


class FourOwners(unittest.TestCase):
    def setUp(self):
        case=column.Columns('test_attachment_and_complete_return')
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.fixture=case.fixture

    def ballot(self, name=None):
        group,owners,_=self.fixture(2,[0],name=name,sp=False,restart=True,columns=True)
        on=Transition(group.service,3,'tester',tuple(o.rank for o in owners),True,True,False,'enable')
        groups=group.routing[0]
        boots={str(o.rank):o.boot for o in owners}
        raw=replace(group,restart_key=None)
        tx=ColumnCommit(raw,on,groups=wire(groups),boots=boots)
        self.assertEqual(tx.group,group)
        views=[ColumnReaders(o,sys.modules['torch_npu']) for o in owners]
        ready=[o.precommit() for o in owners]
        return tx,replace(on,action='disable'),views,wire(ready)

    def active(self,name=None):
        tx,off,views,ready=self.ballot(name)
        tx.prepare(ready)
        rows=wire([reader.owner.install(ready) for reader in views])
        tx.wrote(rows)
        return tx,off,views,rows

    def replay(self,name=None):
        tx,off,views,rows=self.active(name)
        seen,stops,proofs=[],[],[]
        # Each Worker has its own interpreter in vLLM. Simulate one at a time
        # so that the test never shares the global operator bindings.
        for reader in views:
            with ExitStack() as stack:
                model=column.Replay(reader,stack)
                seen.append(reader.activate(wire(rows)))
                for layer in model.layers:
                    layer.forward()
                proofs.append(reader.session.report())
                stops.append(reader.stop(off,'close-1'))
        return tx,off,wire(seen),wire(proofs),wire(stops)

    def test_install_observe_and_hold(self):
        for name in (None,W4_CODE):
            tx,off,acks,reports,receipts=self.replay(name)
            self.assertIsNone(tx.attached(acks)['actual_consumption'])
            proof=tx.consumed(reports)
            self.assertEqual((proof['tokens'],proof['layer_pairs'],proof['remote_to_idle']),(3,24,12))
            self.assertFalse(proof['final_contribution_proven'])
            held=tx.stopped(off,'close-1',receipts)
            self.assertEqual(held['exit_code'],5)
            self.assertTrue(held['stop_proven'] and held['restart_required'])
            self.assertFalse(held['traffic_released'] or held['release_allowed'] or
                             held['recovery_proven'] or held['counts_as_online_clean'])
            self.assertEqual(tx.phase,'restart_pending')
            self.assertRaises(ValueError,tx.stopped,off,'close-1',receipts)

    def test_lost_vote_no_write_and_wrong_owner(self):
        tx,off,views,ready=self.ballot()
        for bad in (ready[:-1],ready[::-1],ready[:3]+[ready[0]]):
            held=deepcopy(tx)
            self.assertRaises(ValueError,held.prepare,bad)
            self.assertEqual(held.phase,'uncertain')
            self.assertRaises(ValueError,held.prepare,ready)
        self.assertTrue(all(not v.owner.status()['attempted'] for v in views))
        self.assertRaisesRegex(ValueError,'EP_COMMIT_IDENTITY',ColumnCommit,
            replace(tx.group,restart_key=None),replace(off,action='enable'),
            groups=tx.groups[::-1],boots={str(r):b for r,b in tx.members})
        tx.prepare(ready)
        partial=[v.owner.install(ready) for v in views[:-1]]
        self.assertRaisesRegex(ValueError,'EP_SCALE_GROUP',tx.wrote,partial)
        self.assertEqual(tx.phase,'uncertain')
        self.assertFalse(views[-1].owner.status()['attempted'])
        self.assertRaises(ValueError,tx.stopped,off,'close-1',[])

    def test_replaced_readback_not_hidden_by_same_ballot(self):
        tx,_,views,rows=self.active()
        rows[-1]['layers'][0]['protected']='1'*64
        self.assertEqual(tx.group.reconcile(rows,phase='applied')['ballot'],tx.ready)
        self.assertRaisesRegex(ValueError,'EP_COMMIT_LOCAL_READBACK',views[-1].applied,rows)
        self.assertIsNone(views[-1].session)
        self.assertIsNone(views[-1].decision)

    def test_different_attachment_views_missing_stop_and_late_results(self):
        tx,off,acks,_,receipts=self.replay()
        for index in (0,3):
            bad=deepcopy(acks)
            bad[index]['readbacks']='a'*64
            self.assertRaisesRegex(ValueError,'EP_COMMIT_ATTACH',deepcopy(tx).attached,bad)
        self.assertRaises(ValueError,deepcopy(tx).attached,acks[:-1])
        tx.attached(acks)
        for ctx,op,rows in ((replace(off,generation=5),'close-1',receipts),
                            (off,'close-2',receipts),(off,'close-1',receipts[:-1]),
                            (off,'close-1',receipts[::-1])):
            held=deepcopy(tx)
            self.assertRaises(ValueError,held.stopped,ctx,op,rows)
            self.assertEqual(held.phase,'uncertain')
            self.assertRaises(ValueError,held.stopped,off,'close-1',receipts)

    def test_terminal_clean_in_paired_control(self):
        import asyncio
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from dcatpfi_tools import service_dedicated as dp
        from test_dedicated_wide import in_process
        commit,off,acks,_,receipts=self.replay()
        commit.attached(acks)
        stops={r['rank']:r for r in receipts}
        name=commit.group.name
        key=[off.service,off.owner,off.generation,name]
        for fault in ('none','mixed','missing','stale','pending_input','no_owner'):
            c=dp.PairedControl.__new__(dp.PairedControl)
            c.column_commit=deepcopy(commit)
            c.single=c.v41=False
            c.prefix=True
            c.pair=('q4',2)
            c.groups=commit.groups
            c.boots={str(r):b for r,b in commit.members}
            c.members=off.ranks
            c.identity=[dict(rank=r,runtime=dict(runner='v2')) for r in c.members]
            c.service=off.service
            c.census={'apis':[0]}
            c.pinned=dict(site='w4',column_decision=commit.attachments)
            if fault=='no_owner':
                c.pinned['column_decision']='0'*64
            c.current=dict(key=key)
            calls=[]
            paused=False

            def row(e,r):
                return dict(rank=r,engine=e,boot=c.boots[str(r)],ok=True,synchronized=True,
                            encoder=dict(request_inputs=0,caches=dict(encoder_outputs=0)),binding=key)
            async def status(stage):
                assert stage=='status'
                return [row(e,r) for e,g in enumerate(c.groups) for r in g]
            async def confirm(*args):
                return [dict(accepted=3,complete=3)]
            async def utility(method,*args):
                nonlocal paused
                calls.append(method)
                if method=='has_work':
                    return [False,False]
                if method=='is_scheduler_paused':
                    return [paused,paused]
                if method=='is_running':
                    return [True,True]
                if method=='pause_generation':
                    paused=True
                    return [None,None]
                assert method=='collective_rpc' and paused
                stage,data=args[2]
                calls.append(stage)
                assert stage in ('drained','applied')
                reply=[]
                for e in (1,0):
                    rows=[]
                    for r in reversed(c.groups[e]):
                        value=dict(row(e,r),**off.stamp(),operation=data['operation'],name=name,
                                   site='w4',stage=stage,ready=True)
                        if stage=='applied':
                            value.update(binding=None,restart_required=True,recovery_required=True,
                                         release_allowed=False,recovery_proven=False,column_stop=stops[r])
                            if r==c.members[-1]:
                                if fault=='mixed':
                                    value.update(partial_write=True)
                                if fault=='missing':
                                    continue
                                if fault=='stale':
                                    value['column_stop']=dict(stops[r],operation='old')
                                if fault=='pending_input':
                                    value['encoder']['request_inputs']=1
                        rows.append(value)
                    reply.append(rows)
                return reply
            client=SimpleNamespace(call_utility_all_async=utility)
            c.d=SimpleNamespace(front={'engines':[1,0]},args=None,client=client,
                                engine=SimpleNamespace(engine_core=client))
            c.rpc=status
            with TemporaryDirectory() as base, patch.object(dp,'lease',in_process), \
                    patch.object(dp,'frontend',return_value=c.d.front), \
                    patch.object(dp,'scope',return_value=[name]), \
                    patch.object(dp.secrets,'token_hex',return_value='close-1'):
                root=Path(base)
                c.gate=SimpleNamespace(root=root,quarantined=False,index=0,confirm=confirm)
                c.gate.abort=lambda reason:dp.PairGate.abort(c.gate,reason)
                dp.save(root/'open',dict(run=c.service))
                reply=asyncio.run(c.switch(off,name,dict(site='w4'),0))
                self.assertEqual(calls.count('applied'),1,reply['code'])
                self.assertNotIn('resume_scheduler',calls)
                self.assertTrue(paused and c.gate.quarantined and (root/'isolated').exists())
                self.assertFalse((root/'open').exists())
                self.assertEqual(dp.read_record(root/'hold')['operation'],'close-1')
                self.assertEqual(reply['exit_code'],5)
                self.assertTrue(reply['recovery_required'])
                self.assertFalse(reply.get('recovery_proven') or reply['traffic_released'])
                self.assertEqual(bool(reply.get('stop_proven')),fault=='none',reply['code'])
                if fault=='none':
                    self.assertEqual(reply['code'],'RESTART_REQUIRED')
                    self.assertFalse(reply['counts_as_online_clean'])
