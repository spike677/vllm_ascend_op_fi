"""Two distinct output shards, under a real snapshot barrier. CPU only."""
import unittest
from copy import deepcopy
from types import SimpleNamespace as Obj
from unittest.mock import patch
from time import monotonic_ns

import torch

from fault_injection.b3.service_expert_binding import GroupedBinding, GroupScope, PERSISTENT
from fault_injection.b3.service_expert_encoding import scale_words, scale_floats
from fault_injection.b3.service_expert_w13 import (collect,check_sizes,KIND,FIELD,DOMAIN,
                                                   check_agreement,unpack)
from fault_injection.b3.service_projection_binding import pin
from fault_injection.b3.service_projection_snapshots import check_group,check_capacity,STRATEGY
from fault_injection.b3.service_snapshot_ballot import verify_measurement,verify_barriers
from fault_injection.b3.service_snapshot_budget import workspace
from fault_injection.b3.service_worker import RECIPES
import test_projection_grouped as packets


NAME,=PERSISTENT
PATH='layers.0.mlp.experts.routed_experts'
SCOPE=dict(reader_kind=KIND,paths=[PATH],field=FIELD,domain=DOMAIN,
           recovery=STRATEGY,experts=2,intermediate=8,hidden=8,readers={})
MEMBERS=[0,1]
CTX=dict(service='service',generation=1,owner='owner',action='enable')


def build(rank):
    base=torch.arange(1.,17.).view(2,8)
    if rank:
        base[0,4:]*=4
        base[1,:4]*=3
    module=Obj(w13_weight=torch.zeros(2,8,1,dtype=torch.int32),
               w2_weight=torch.zeros(2,4,1,dtype=torch.int32),
               w13_weight_scale=scale_words(base),w2_weight_scale=scale_words(base.unsqueeze(1)),
               w13_scale_bias=torch.zeros_like(base),w2_scale_bias=torch.ones_like(base),
               quant_method=Obj(apply=lambda:None))
    model=Obj(get_submodule={PATH:module}.__getitem__)
    key='experts',0
    record=pin(model,'layers',0,'experts')
    scope=GroupScope(NAME,'ticket'+str(rank),((PATH,(('experts',0,None),)),))
    cache=Obj(prefix='layers',pins={key:record},model=model,aliases={key:{key}},revoked=False)
    runner=Obj(model=model)
    inv=Obj(site=PATH,runner=runner,cache=cache,layers=[Obj(layer=0,path=PATH)],epoch='boot'+str(rank),
            identity=dict(rank=rank,tp=MEMBERS),current=lambda _:cache.pins[key].check_live(model,'layers'))
    target=Obj(scope=scope,inventory=inv,facts=dict(dispatch=SCOPE,ticket=scope.ticket,rank=rank))
    inv.targets={NAME:target}
    return GroupedBinding(runner,target,None),module,base


class Dual(unittest.TestCase):
    def setUp(self):
        pair=[build(r) for r in MEMBERS]
        self.bindings,self.modules,self.base=zip(*pair)
        self.sites=[b.target.facts for b in self.bindings]
        self.ev={'operation':'op'}
        self.blocks=[]

    def stage(self,stage,*,packet=None):
        rows=self.ev[stage]=[]
        t=monotonic_ns()
        for rank,b in enumerate(self.bindings):
            def capacity(inv,device):
                return dict(host='local-instance',device='npu:'+str(rank),inventory=inv,
                            available=dict(host=1<<30,device=1<<30),temporary=workspace(inv))
            with patch('fault_injection.b3.service_projection_snapshots.sample',capacity):
                vote=self.ev['allocation_budget']['votes'][str(rank)] if stage=='drained' else None
                reply=b.step(stage,CTX,NAME,operation='op',vote=vote,domain=packet)
            if stage=='drained':
                self.blocks.append(reply.pop('_local_maxima'))
            rows.append(dict(CTX,**reply,rank=rank,boot=b.target.inventory.epoch,
                             ok=True,synchronized=True,stage=stage,binding=None,site=PATH,
                             name=NAME,operation='op'))
        if stage!='drained':
            before=stage=='budget'
            self.ev['allocation_budget' if before else 'remaining_budget']=verify_measurement(
                rows,MEMBERS,self.sites,'weight_scale',stage,[t,monotonic_ns()],'op',
                prepared=None if before else self.ev['drained'])
        return rows

    def prepare(self):
        self.stage('budget')
        rows=self.stage('drained')
        check_group('weight_scale',self.sites,rows)
        check_capacity('weight_scale',self.sites,rows,MEMBERS)
        return collect(rows,MEMBERS,'op',self.blocks)

    def approve(self):
        self.stage('reserved',packet=self.prepare())
        verify_barriers('weight_scale',self.sites,MEMBERS,self.ev)
        for r,b in enumerate(self.bindings):
            b._journal.approve('applied','op',self.ev['remaining_budget']['votes'][str(r)])

    def test_shards_global_maxima_gate_up_and_exact_recovery(self):
        self.approve()
        applied=[]
        expected=torch.tensor([[4.,32.],[36.,16.]])*RECIPES[NAME].gain
        for r,b in enumerate(self.bindings):
            j=b._journal
            j.install()
            j.reader(PATH,self.modules[r])
            value=scale_floats(self.modules[r].w13_weight_scale)
            self.assertTrue(torch.equal(value.reshape(2,2,4),expected.unsqueeze(-1).expand(2,2,4)))
            applied.append(dict(rank=r,written=j.evidence()))
        check_group('weight_scale',self.sites,self.ev['drained'],applied)
        for r,b in enumerate(self.bindings):
            b._journal.restore()
            self.assertEqual(b.audit()['operands'],self.ev['drained'][r]['unmodified'])
            self.assertTrue(torch.equal(self.modules[r].w13_weight_scale,scale_words(self.base[r])))

    def with_offsets(self):
        from fault_injection.b3.service_expert_binding import ADAPTER, dimensions
        from fault_injection.b3.service_expert_storage import OFFSETS
        for b,m in zip(self.bindings,self.modules,strict=True):
            inv=b.target.inventory
            m.w13_weight_offset=torch.zeros(2,8,1)
            m.w2_weight_offset=torch.zeros(2,8,1)
            record=pin(inv.cache.model,'layers',0,'experts')
            dimensions(record,2,8,4,lambda x:29 if x.dtype==torch.int32 else 2)
            inv.cache.pins['experts',0]=record
            b.target.facts['dispatch']=dict(SCOPE,adapter=ADAPTER,protected_offsets=list(OFFSETS))

    def test_offsets_counted_not_written(self):
        self.with_offsets()
        self.test_shards_global_maxima_gate_up_and_exact_recovery()
        for r,b in enumerate(self.bindings):
            proof=self.ev['drained'][r]['unmodified']
            self.assertEqual(proof['count'],8)
            self.assertNotEqual(proof['sha256'],proof['quant_sha256'])
            self.assertEqual(self.ev['drained'][r]['undo']['bytes'],128)
            self.assertEqual(set(proof['offsets']),{PATH+'.w13_weight_offset',PATH+'.w2_weight_offset'})
            self.assertEqual(b.audit()['operands'],proof)

    def test_offset_pair_missing_alias_or_replaced(self):
        from fault_injection.b3.service_expert_binding import dimensions
        for fault in ('missing','reshaped','alias','extra'):
            self.setUp()
            self.with_offsets()
            b,m=self.bindings[0],self.modules[0]
            if fault=='missing':
                del m.w2_weight_offset
            elif fault=='reshaped':
                m.w13_weight_offset=m.w13_weight_offset.squeeze(-1)
            elif fault=='extra':
                m.fused_w2_scale=m.w2_weight_scale
            else:
                m.w2_weight_offset=m.w13_weight_offset
            record=pin(b.target.inventory.cache.model,'layers',0,'experts')
            b.target.inventory.cache.pins['experts',0]=record
            with self.assertRaisesRegex(ValueError,'FIELDS|LAYOUT|ALIAS'):
                dimensions(record,2,8,4,lambda x:29 if x.dtype==torch.int32 else 2)
                self.stage('budget')
            self.assertTrue(torch.equal(m.w13_weight_scale,scale_words(self.base[0])))

    def test_offset_bytes_drift_blocks_clean_audit(self):
        self.with_offsets()
        self.approve()
        b=self.bindings[0]
        b._journal.install()
        b._journal.reader(PATH,self.modules[0])
        b._journal.restore()
        # Bypass the version counter to check the independent byte proof.
        self.modules[0].w2_weight_offset.data.fill_(1)
        with self.assertRaisesRegex(ValueError,'QSA_OPERAND_CHANGE'):
            b.audit()

    def test_vote_failure_zero_write_and_release(self):
        for defect in ('op','missing','duplicate','rank','scope','boot','local','nan'):
            self.setUp()
            p=self.prepare()
            first=p['packets'][0]
            if defect=='op':
                p['operation']='other'
            elif defect=='missing':
                p['packets'].pop()
            elif defect=='duplicate':
                p['packets'][1]=first
            elif defect=='rank':
                p['packets'].reverse()
            elif defect=='local':
                first['words'][0]+=1
            elif defect=='nan':
                first['words'][0]=0x7fc00000
            else:
                first[defect]='stale'
            with self.assertRaises(ValueError):
                self.stage('reserved',packet=p)
            for b in self.bindings:
                self.assertTrue(b.audit()['idle_audit'])
                self.assertIsNone(b._journal)

    def test_mismatched_second_rank_does_not_commit(self):
        self.stage('reserved',packet=self.prepare())
        for key in ('basis','target_sha256','rank','domains'):
            bad=deepcopy(self.ev['reserved'])
            bad[1][key]='drift'
            with self.assertRaises(ValueError):
                check_agreement('op',self.ev['drained'],bad,MEMBERS)
        for b in self.bindings:
            self.assertTrue(b.audit()['bytes_verified'])

    def test_error_after_copy_undo_and_untouched_peer(self):
        self.approve()
        one,two=self.bindings
        j=one._journal
        with patch.object(j.pair,'verify',side_effect=RuntimeError('after-copy')):
            with self.assertRaisesRegex(RuntimeError,'after-copy'):
                j.install()
        self.assertFalse(torch.equal(self.modules[0].w13_weight_scale,scale_words(self.base[0])))
        j.restore()
        self.assertTrue(one.audit()['bytes_verified'] and two.audit()['bytes_verified'])

    def test_empty_readback_and_bad_word(self):
        with self.assertRaises(ValueError):
            check_sizes(SCOPE,{},2)
        for block in ([0,2],[1,True],[1,2,3],[0x7f800000,1]):
            with self.assertRaises(ValueError):
                unpack(block,1)

    def test_missing_peer_and_wrong_phase(self):
        self.prepare()
        with self.assertRaises(ValueError):
            collect(self.ev['drained'],MEMBERS,'old',self.blocks)
        with self.assertRaises(ValueError):
            collect(self.ev['drained'],MEMBERS,'op',self.blocks[:1])
        for b in self.bindings:
            with self.assertRaises(ValueError):
                b._journal.install()
            b.audit()

    def test_invalid_scope_never_allocates(self):
        b=self.bindings[0]
        b.target.inventory.cache.aliases['experts',0].add(('experts',1))
        with self.assertRaisesRegex(ValueError,'ALIAS'):
            b.step('budget',CTX,NAME,operation='op')
        self.assertIsNone(b._journal)

    def test_real_scale_argument_only_w13(self):
        for role,fused in [('w13',True),('w13',False),('w2',False)]:
            with patch.object(packets,'SPEC',RECIPES[NAME]):
                edge,kw=packets.Grouped().packet(role,fused)
            source=edge.s.view(torch.int32).clone()
            _,report=edge.invoke(lambda **x:True,(),kw,fused=fused,current_stream=lambda:3)
            self.assertTrue(torch.equal(edge.s.view(torch.int32),source))
            self.assertEqual(report['changed'],len(edge.rows.indices) if role=='w13' else 0)
            self.assertEqual(report['valid'],4)


class ExpertOwners(unittest.TestCase):
    stage=Dual.stage

    def setUp(self):
        from fault_injection.b3.service_expert_binding import ADAPTER
        from fault_injection.b3.service_expert_ownership import Placement
        from fault_injection.b3.service_expert_w13 import WHOLE
        Dual.setUp(self)
        Dual.with_offsets(self)
        self.place=Placement.contiguous(epoch='run',members=(1,0),experts=4)
        for r,(b,m) in enumerate(zip(self.bindings,self.modules,strict=True)):
            inv=b.target.inventory
            inv.placement=self.place
            slot=self.place.slots[1-r]
            m.ascend_expert_map=torch.tensor([slot.index(i) if i in slot else -1
                                             for i in range(4)],dtype=torch.int32)
            inv.cache.pins['experts',0]=pin(inv.cache.model,'layers',0,'experts')
            inv.identity.update(replica=dict(world=MEMBERS),tp=[r])
            b.target.facts['dispatch'].update(domain=WHOLE,experts=4,intermediate=4,
                placement=dict(logical_count=4,slots=[[0,1],[2,3]],physical_to_logical=[0,1,2,3],
                               ep=[1,0]),map_element_bytes=4)
            b.target.facts['ownership']=dict(placement=self.place.identity)

    def prepare(self):
        self.stage('budget')
        rows=self.stage('drained')
        check_group('weight_scale',self.sites,rows,placement=self.place)
        check_capacity('weight_scale',self.sites,rows,MEMBERS)
        self.stage('reserved',packet=collect(rows,MEMBERS,'op',self.blocks))
        verify_barriers('weight_scale',self.sites,MEMBERS,self.ev,placement=self.place)

    def test_no_cross_expert_peak_merge(self):
        from fault_injection.b3.service_expert_binding import prepared_shards
        self.prepare()
        held=self.ev['drained']
        self.assertTrue(prepared_shards(held,{str(r):s for r,s in enumerate(self.sites)},MEMBERS))
        applied=[]
        originals=[]
        for rank,b in enumerate(self.bindings):
            m=self.modules[rank]
            originals.append(m.w13_weight_scale.clone())
            journal=b._journal
            journal.approve('applied','op',self.ev['remaining_budget']['votes'][str(rank)])
            journal.install()
            journal.reader(PATH,m)
            actual=scale_floats(m.w13_weight_scale).view(2,2,4)
            expected=self.base[rank].view(2,2,4).amax(-1)*RECIPES[NAME].gain
            self.assertTrue(torch.equal(actual,expected[:,:,None].expand_as(actual)))
            applied.append(dict(rank=rank,written=journal.evidence()))
        check_group('weight_scale',self.sites,held,applied,placement=self.place)
        self.assertNotEqual(*[x['written']['target_sha256'] for x in applied])
        for r,b in enumerate(self.bindings):
            b._journal.restore()
            self.assertEqual(b.audit()['operands'],held[r]['unmodified'])
            self.assertTrue(torch.equal(self.modules[r].w13_weight_scale,originals[r]))

    def test_bad_placement_does_not_commit(self):
        self.prepare()
        for key in ('placement','local_peak_sha256'):
            changed=deepcopy(self.ev)
            changed['reserved'][1][key]='f'*64
            with self.assertRaisesRegex(ValueError,'LOCAL_DOMAIN'):
                verify_barriers('weight_scale',self.sites,MEMBERS,changed,placement=self.place)
        with self.assertRaises(ValueError):
            check_group('weight_scale',self.sites,self.ev['drained'])
        for r,b in enumerate(self.bindings):
            b.audit()
            self.assertTrue(torch.equal(self.modules[r].w13_weight_scale,scale_words(self.base[r])))
