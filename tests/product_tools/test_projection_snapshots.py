"""Real prebound readers, both runners, and per-Worker undo failure boundaries."""
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_qsa_prebound as q
from fault_injection.b3 import service_v41_prebound as v
from fault_injection.b3.service_projection import PersistentOperands
from fault_injection.b3.service_projection_snapshots import SnapshotSet
from fault_injection.b3.service_worker import RECIPES
import test_qsa_prebound as qfixture
import test_v41_prebound as vfixture


def stamp(g=1):
    return dict(service='dedicated',owner='cpu',generation=g,action='enable')


def local_step(binding,stage,ctx,name):
    """One Worker fixture. The separate ballot tests drive whole groups."""
    from fault_injection.b3.environment import fingerprint
    from fault_injection.b3.service_snapshot_budget import workspace
    rank=binding.target.inventory.identity['rank']
    def capacity(inv,device):
        return dict(host='local-instance',device='npu:'+str(rank),inventory=inv,
                    available=dict(host=10**9,device=10**9),
                    temporary=workspace(inv))
    op='unit-'+str(ctx['generation'])
    with patch('fault_injection.b3.service_projection_snapshots.sample',capacity):
        if stage=='drained':
            request=binding.step('budget',ctx,name,operation=op)
            undo=binding.step('drained',ctx,name,operation=op,vote=fingerprint(request['demand']))
            ready=binding.step('reserved',ctx,name,operation=op)
            binding.test_vote=fingerprint(ready['demand'])
            return undo
        return binding.step(stage,ctx,name,operation=op,vote=binding.test_vote)


class SnapshotTests(unittest.TestCase):
    setUp=qfixture.Prebound.setUp
    build=qfixture.Prebound.build

    def test_two_models_real_consumers_clean_reopen(self):
        for model in (q,v):
            if model is q:
                sim,inv=self.build(1,q.PERSISTENT)
                run=lambda:sim.run(5)
                paths=20
            else:
                sim=vfixture.configured(1)
                inv=v.Inventory(sim.runner,sim.identity,sim.cache,sim.ops,names=q.PERSISTENT,links=sim.links)
                run=sim.run
                paths=6
            with patch.object(v,'stream',lambda:1):
                for name in q.PERSISTENT:
                    target=inv.targets[name]
                    b=model.ProducerBinding(sim.runner,target,sim.ops)
                    for generation in (1,2):
                        s=stamp(generation)
                        before=local_step(b,'drained',s,name)
                        fields=before['undo']['before']
                        self.assertEqual(before['undo']['paths'],paths)
                        receipt=local_step(b,'applied',s,name)['written']
                        self.assertEqual(receipt['modified'].keys(),fields.keys())
                        self.assertTrue(all(r['elements']>0 and r['sha256']!=fields[k]['sha256']
                                            for k,r in receipt['modified'].items()))
                        for i in (1,2):
                            run()
                            report=b.snapshot()
                            self.assertEqual(report['snapshot'],receipt)
                            self.assertEqual(report['attempts']['hits'],i*paths)
                            self.assertEqual(report['events']['persistent_reads'],i*paths)
                            self.assertEqual(set(report['physical_reads'].values()),{i})
                            self.assertFalse(any(report['changed_rows'].values()))
                        self.assertEqual(report['unobserved'],[])
                        stop=dict(s,action='disable')
                        b.step('drained',stop,name)
                        done=b.step('applied',stop,name)
                        self.assertEqual(done['operands'],before['unmodified'])
                        self.assertEqual(done['final'],report)
                        restored=done['physical_recovery']
                        self.assertEqual({x['field'] for x in restored},fields.keys())
                        for row in restored:
                            self.assertEqual(row['restored_sha256'],fields[row['field']]['sha256'])
                        self.assertTrue(b.audit()['idle_audit'])
                        self.assertIsNone(b._journal)

    def test_late_prepare_failure_or_drift_prevents_earlier_writes(self):
        rig,inv=self.build(0,q.PERSISTENT)
        name=q.PERSISTENT[0]
        target=inv.targets[name]
        with self.assertRaisesRegex(ValueError,'BUDGET'):
            SnapshotSet(target,RECIPES[name],'qsa_index',budget=1)
        b=q.ProducerBinding(rig.runner,target,rig.ops)
        local_step(b,'drained',stamp(),name)
        item=list(b._journal.entries.values())[-1][1]
        item.module.weight[0,0]=3
        with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED|DRIFT'):
            local_step(b,'applied',stamp(),name)
        self.assertFalse(b._journal.attempted)
        self.assertTrue(all(not x.changes for _,x in b._journal.entries.values()))

    def test_corrupt_last_backup_rejects_all_before_first_copy(self):
        for name in q.PERSISTENT:
            rig,inv=self.build(0,q.PERSISTENT)
            b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
            local_step(b,'drained',stamp(),name)
            journal=b._journal
            item=list(journal.entries.values())[-1][1]
            item.prepared[-1].saved.view(torch.uint8).flatten()[0]^=1
            with self.assertRaisesRegex(ValueError,'QMM_UNDO_DRIFT'):
                local_step(b,'applied',stamp(),name)
            self.assertFalse(journal.attempted)
            self.assertTrue(all(not x.changes for _,x in journal.entries.values()))

    def test_corrupt_first_backup_prevents_partial_reverse_restore(self):
        for name in q.PERSISTENT:
            rig,inv=self.build(0,q.PERSISTENT)
            b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
            local_step(b,'drained',stamp(),name)
            journal=b._journal
            journal.approve('applied','unit-1',b.test_vote)
            journal.install()
            journal.entries[journal.attempted[0]][1].prepared[0].saved.view(torch.uint8).flatten()[0]^=1
            with self.assertRaisesRegex(ValueError,'QMM_UNDO_DRIFT'):
                journal.restore()
            self.assertFalse(journal.restored or journal.closed or journal.active)
            self.assertTrue(all(item.changes for _,item in journal.entries.values()))
            for _,item in journal.entries.values():
                item.verify()

    def test_partial_set_owner_and_reverse_rollback(self):
        for name in q.PERSISTENT:
            rig,inv=self.build(0,q.PERSISTENT)
            b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
            before=local_step(b,'drained',stamp(),name)
            original=PersistentOperands.install
            attempted=[]
            def fail(item):
                attempted.append(item)
                original(item)
                if len(attempted)==3:
                    raise RuntimeError('interrupted after three writes')
            with patch.object(PersistentOperands,'install',fail):
                with self.assertRaisesRegex(RuntimeError,'interrupted'):
                    local_step(b,'applied',stamp(),name)
            with self.assertRaisesRegex(ValueError,'OWNER'):
                b.step('rolled_back',dict(stamp(),owner='foreign'),name)
            done=b.step('rolled_back',stamp(),name)
            self.assertEqual(done['operands'],before['unmodified'])
            self.assertEqual(len(done['physical_recovery']),sum(len(x.sealed) for x in attempted))
            self.assertIsNone(b.key)

    def test_alias_and_fp32_drift_do_not_arm(self):
        rig,inv=self.build(0,q.PERSISTENT)
        name=q.PERSISTENT[1]
        target=inv.targets[name]
        key=next(k for k in inv.cache.pins if k[0]=='qkv')
        inv.cache.aliases[key].add(('qsa_index',key[1]))
        with self.assertRaisesRegex(ValueError,'ALIAS'):
            SnapshotSet(target,RECIPES[name],'qsa_index')
        inv.cache.aliases[key]={key}
        module=inv.cache.pins[key].methods[0]
        with patch.object(module,'weight_scale_fp32',module.weight_scale_fp32.clone()):
            with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):
                SnapshotSet(target,RECIPES[name],'qsa_index')

    def test_shifted_backings_rejected_before_snapshot_even_for_local_layer(self):
        for name in q.PERSISTENT:
            rig,inv=self.build(0,q.PERSISTENT)
            field=RECIPES[name].mode
            src=getattr(rig.layers[0][0],field)
            data=bytearray((src.numel()+1)*src.element_size())
            for i in (0,1):
                view=torch.frombuffer(data,offset=i*src.element_size(),count=src.numel(),
                                      dtype=src.dtype).view_as(src)
                setattr(rig.layers[i][0],field,view.fill_(1))
            digest,doc=qfixture.release()
            spec=doc['models']['q4']
            text=rig.runner.vllm_config.model_config.hf_text_config
            spec['geometry']={k:getattr(text,k) for k in spec['geometry']}
            cache=qfixture.BoundInventory(rig.runner,inv.identity,inv.epoch,digest,spec)
            layers={pin.methods[0]:layer for (role,layer),pin in cache.pins.items() if role=='qkv'}
            def journal(selected=None):
                bindings=q.Inventory(rig.runner,inv.identity,cache,rig.ops,
                                     names=q.PERSISTENT,weight_layers=selected)
                return SnapshotSet(bindings.targets[name],RECIPES[name],'qsa_index')
            with self.assertRaisesRegex(ValueError,'PERSISTENT_RANGE_ALIAS'):
                journal()
            if field=='weight':
                with self.assertRaisesRegex(ValueError,'PERSISTENT_RANGE_ALIAS'):
                    journal((layers[rig.layers[0][0]],))
                safe=journal((layers[rig.layers[2][0]],))
                self.assertEqual(len(safe.entries),2)
                self.assertFalse(safe.saved or safe.attempted)

    def test_restore_failure_does_not_release_owner(self):
        rig,inv=self.build(1,q.PERSISTENT)
        name=q.PERSISTENT[0]
        b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
        local_step(b,'drained',stamp(),name)
        local_step(b,'applied',stamp(),name)
        stop=dict(stamp(),action='disable')
        b.step('drained',stop,name)
        with patch('fault_injection.b3.storage.Snapshot.restore',side_effect=RuntimeError('device offline')):
            with self.assertRaisesRegex(RuntimeError,'device offline'):
                b.step('applied',stop,name)
        self.assertTrue(b.key)
        self.assertFalse(b._journal.closed)
        with self.assertRaisesRegex(ValueError,'NOT_IDLE'):
            b.audit()

    def test_all_ranks_must_agree_before_and_after_and_rollback_one_side(self):
        from copy import deepcopy
        from fault_injection.b3.service_projection_snapshots import check_group
        from dcatpfi_tools.service_dedicated_worker import scope
        import os
        for family,profile in [('qsa','isolated-q4-1x2'),('v41','isolated-v41-1x2')]:
            with patch.dict(os.environ,DCAT_DEDICATED_TASK=family+'-snapshots',DCAT_DEDICATED_DP=profile):
                self.assertEqual(scope(),q.PERSISTENT)
        for name in q.PERSISTENT:
            mode=RECIPES[name].mode
            pairs=[self.build(i,q.PERSISTENT) for i in range(2)]
            sites=[inv.targets[name].facts for _,inv in pairs]
            bindings=[q.ProducerBinding(s.runner,inv.targets[name],s.ops) for s,inv in pairs]
            ready=[dict(rank=i,**local_step(b,'drained',stamp(),name)) for i,b in enumerate(bindings)]
            check_group(mode,sites,ready)
            with self.assertRaisesRegex(ValueError,'MEMBERS'):
                check_group(mode,sites,ready[:1])
            bad=deepcopy(ready)
            del bad[1]['undo']['before'][next(iter(bad[1]['undo']['before']))]
            with self.assertRaisesRegex(ValueError,'PREPARE'):
                check_group(mode,sites,bad)
            committed=[dict(rank=i,**local_step(b,'applied',stamp(),name)) for i,b in enumerate(bindings)]
            check_group(mode,sites,ready,committed)
            bad=deepcopy(committed)
            bad[1]['written']['index_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'APPLY'):
                check_group(mode,sites,ready,bad)
            for b in bindings:
                self.assertTrue(b.step('rolled_back',stamp(),name)['bytes_verified'])
            s=stamp(2)
            rows=[dict(rank=i,**local_step(b,'drained',s,name)) for i,b in enumerate(bindings)]
            check_group(mode,sites,rows)
            local_step(bindings[0],'applied',s,name)
            for i,b in enumerate(bindings):
                done=b.step('rolled_back',s,name)
                self.assertTrue(done['idle_audit'])
                self.assertEqual(done['operands'],rows[i]['unmodified'])
                self.assertIsNone(b._journal)

    def test_first_scale_written_before_derived_copy_error(self):
        for submitted in (False,True):
            self.check_interrupted_scale(submitted)

    def check_interrupted_scale(self,submitted):
        rig,inv=self.build(0,q.PERSISTENT)
        name=q.PERSISTENT[1]
        b=q.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
        prepared=local_step(b,'drained',stamp(),name)
        item=next(iter(b._journal.entries.values()))[1]
        fp32=item.module.weight_scale_fp32
        original=torch.Tensor.copy_
        def failed(dst,*args,**kwargs):
            if dst is fp32 and not submitted:
                raise RuntimeError('write response lost')
            result=original(dst,*args,**kwargs)
            if dst is fp32:
                raise RuntimeError('write response lost')
            return result
        with patch.object(torch.Tensor,'copy_',failed):
            with self.assertRaisesRegex(RuntimeError,'write response lost'):
                local_step(b,'applied',stamp(),name)
        result=b.step('rolled_back',stamp(),name)
        self.assertEqual(result['operands'],prepared['unmodified'])
        self.assertEqual(len(result['physical_recovery']),2)
        self.assertTrue(all(x['byte_equal'] for x in result['physical_recovery']))

    def test_before_second_scale_copy_rejects_bad_derived_data(self):
        rig,inv=self.build(0,q.PERSISTENT)
        name=q.PERSISTENT[1]
        target=inv.targets[name]
        main=rig.layers[0][0]
        main.weight_scale_fp32[0]+=1
        with self.assertRaisesRegex(ValueError,'QMM_SCALE_FP32'):
            PersistentOperands(main,RECIPES[name]).prepare()
        with self.assertRaisesRegex(ValueError,'STORAGE_CHANGED'):
            SnapshotSet(target,RECIPES[name],'qsa_index')

    def test_capacity_approval_must_cover_exact_group_before_commit(self):
        from copy import deepcopy
        from fault_injection.b3.service_projection_snapshots import check_group, check_capacity
        from fault_injection.b3.service_snapshot_budget import workspace
        pairs=[self.build(i,q.PERSISTENT) for i in range(2)]
        for name in q.PERSISTENT:
            mode=RECIPES[name].mode
            bindings=[q.ProducerBinding(s.runner,inv.targets[name],s.ops) for s,inv in pairs]
            sites=[inv.targets[name].facts for _,inv in pairs]
            def prepare(i,b):
                row=local_step(b,'drained',stamp(),name)
                inv=b._journal.budget
                cap=dict(host='local-instance',device='npu:'+str(i),boot='b'+str(i),rank=i,
                         inventory=inv,available=dict(host=10**9,device=10**9),
                         temporary=workspace(inv))
                row['undo']['capacity']=cap
                return dict(rank=i,operation='same',boot=cap['boot'],**row)
            rows=[prepare(i,b) for i,b in enumerate(bindings)]
            check_group(mode,sites,rows)
            result=check_capacity(mode,sites,rows,[0,1])
            self.assertTrue(result['capacity_checked'])
            self.assertEqual(len(result['pools']),3)
            for key,value in [('device','npu:0'),('rank',0),('boot','old'),
                              ('available',dict(host=0,device=0)),
                              ('temporary',dict(host=0,device=0))]:
                bad=deepcopy(rows)
                bad[1]['undo']['capacity'][key]=value
                with self.assertRaises(ValueError):
                    check_capacity(mode,sites,bad,[0,1])
            with self.assertRaises(ValueError):
                check_capacity(mode,sites,rows,[1,0])
            for b in bindings:
                self.assertFalse(b._journal.attempted)
                # DedicatedWorker handles no_write by checking key and auditing the idle binding.
                self.assertIsNone(b.key)
                self.assertTrue(b.audit()['bytes_verified'])
                self.assertIsNone(b._journal)
