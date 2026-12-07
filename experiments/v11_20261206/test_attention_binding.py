import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from test_attention_fia_contract import fixture,tensor
from test_contract_topology import fixture as store_fixture
from fault_injection.b3.attention_output_path import COPY,UNIFIED
from fault_injection.b3.attention_binding import review,bind,check_bound
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.foundation_binding import ZERO


def report():
    b,e,f=fixture();dst=tensor('dst',[7,4,8]);flat=tensor('dst',[7,32])
    b.update(sequence=2,rows=dict(status='OBSERVED',request_ids=['r'],request_to_row={'r':0}));b['inputs']['output']=[dst]
    e.update(sequence=6,outputs=[dst]);f.update(sequence=3)
    writer=copy.deepcopy(b);writer.update(sequence=1,call=2,boundary='writer')
    writer_end=copy.deepcopy(e);writer_end.update(sequence=9,call=2,boundary='writer')
    def op(n,schema,inputs,outputs,name,overload=''):
        return dict(kind='operator',sequence=n,call_id=n+100,frame=1,schema=schema,inputs=inputs,outputs=outputs,name=name,overload=overload,namespace=name.split('::')[0])
    view='aten::view(Tensor(a) self, SymInt[] size) -> Tensor(a)'
    source=f['outputs'][0]
    events=[dict(kind='frame_begin',frame=1,sequence=0,scheduler_notices=[{'r':7}]),writer,b,f,
        op(4,view,{'self':[source]},[source],'aten::view'),
        op(5,COPY,{'src':[source],'self':[dst]},[dst],'aten::copy_'),e,
        op(7,view,{'self':[dst]},[dst],'aten::view'),
        op(8,COPY,{'src':[dst],'self':[dst]},[dst],'aten::copy_'),writer_end,
        op(10,UNIFIED,{k:copy.deepcopy(v) for k,v in b['inputs'].items()},[],'vllm::unified_attention_with_output'),
        op(11,view,{'self':[dst]},[flat],'aten::view'),
        dict(kind='module_output',frame=1,sequence=12,site='layer',outputs=[flat]),
        op(13,'aten::mul.Tensor(Tensor self, Tensor other) -> Tensor',{'self':[flat],'other':[tensor('gate',[7,32])]},[tensor('out2',[7,32])],'aten::mul','Tensor'),
        dict(kind='frame_end',frame=1,sequence=14)]
    page=dict(events=events,cursor=0,next_cursor=len(events),total_events=len(events),complete=True,active_frames=0,truncated=False,errors=[],capture_id='cpu',rank=0)
    value=dict(phase='baseline',complete=True,errors=[],roles={'attention.full_attention_backend':['layer']},layouts={'layer':b['geometry']},pages=[page])
    return reseal(value)


def reseal(value):
    for p in value['pages']:p['sha256']=fingerprint({k:v for k,v in p.items() if k!='sha256'})
    value['sha256']=fingerprint({k:v for k,v in value.items() if k!='sha256'})
    return value


class AttentionBindingTests(unittest.TestCase):
    def test_complete_copy_and_outer_module_reach_real_numeric_reader(self):
        proof=review(report())
        self.assertTrue(proof['calls'][0]['join']['downstream_consumer_proven'])
        self.assertFalse(proof['qualification_granted'])

    def test_other_layer_missing_reader_changed_arguments_and_geometry_refuse(self):
        for change in (
            lambda r:r['pages'][0]['events'][12].update(site='other'),
            lambda r:r['pages'][0]['events'][10]['inputs'].update(query=[tensor('other',[7,4,8])]),
            lambda r:r['pages'][0]['events'][13].update(schema='aten::sigmoid(Tensor self) -> Tensor',name='aten::sigmoid',overload=''),
            lambda r:r['layouts']['layer'].update(head_size=16),
            lambda r:r['pages'][0]['events'][8]['inputs'].update(src=[tensor('other',[7,4,8])]),
        ):
            r=copy.deepcopy(report());change(r)
            with self.assertRaises(ValueError):review(reseal(r))

    def runtime(self,size):
        store=store_fixture(size);store.observe_failure('C12','NOT_OBSERVED');proof=report()
        p=NS(last_report=proof,role_sites=proof['roles'],layouts=proof['layouts'],sources={'layer':[]},refs=[],check_current=lambda **kw:None)
        r=NS(attention_contracts=p,contract_store=store,owner=None,in_step=False,rank=0,boot_id=store.boot_id,
            group=NS(members=tuple(range(size))),audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
        r.exchange=lambda row:[dict(copy.deepcopy(row),rank=i) for i in r.group.members]
        return r

    def test_all_rank_binding_only_c12_and_changed_identity_revokes(self):
        for size in (1,2,4,8):
            r=self.runtime(size);before=copy.deepcopy(r.contract_store.bindings['C11'])
            with patch('fault_injection.b3.attention_binding.current'):bind(r)
            self.assertEqual(r.contract_store.bindings['C12']['status'],'PASS')
            self.assertEqual(r.contract_store.bindings['C11'],before)
            def changed(**kw):raise ValueError('changed')
            r.attention_contracts.check_current=changed
            with self.assertRaisesRegex(ValueError,'changed'):check_bound(r)
            self.assertNotEqual(r.contract_store.bindings['C12']['status'],'PASS')

    def test_missing_duplicate_or_diverged_rank_never_grants(self):
        for exchange in (lambda row:[row],lambda row:[row,row],lambda row:[row,dict(row,rank=1,frames='other')],lambda row:[row,dict(row,rank=1,reason='REFUSED')]):
            r=self.runtime(2);r.exchange=exchange
            with patch('fault_injection.b3.attention_binding.current'):
                with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
            self.assertNotEqual(r.contract_store.bindings['C12']['status'],'PASS')


if __name__=='__main__':unittest.main()
