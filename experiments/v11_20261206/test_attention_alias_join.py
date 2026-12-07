import copy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from test_attention_binding import report as attention_report,reseal
from test_attention_fia_contract import tensor
from test_contract_topology import fixture as store_fixture
from fault_injection.b3.attention_alias_fragment import EMPTY,VIEW
from fault_injection.b3.attention_alias_join import review
from fault_injection.b3.attention_alias_binding import bind,check_bound
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.foundation_binding import ZERO


def report(fault=False):
    value=attention_report();events=value['pages'][0]['events']
    base=tensor('base' if fault else 'dst',[7,32]);view=tensor(base['storage_id'],[7,4,8])
    allocation=dict(kind='operator',frame=1,schema=EMPTY,inputs={},outputs=[base],name='aten::empty',overload='memory_format',namespace='aten',call_id=500)
    alias=dict(kind='operator',frame=1,schema=VIEW,inputs={'self':[base]},outputs=[view],name='aten::view',overload='',namespace='aten',call_id=501)
    events[1:1]=[allocation,alias]
    if fault:
        start=dict(kind='alias_writer_begin',frame=1,site='layer',call=999,boundary='writer',inputs={'output':[view]},base=[base],base_sha256='a'*64)
        proof=dict(writer_calls=1,private_writer_storage=True,base_writeback=False,base_before='a'*64,base_after='a'*64,saved_original='a'*64,completed_writer='b'*64)
        proof['sha256']=fingerprint(proof)
        end=dict(kind='alias_writer_end',frame=1,site='layer',call=999,writer_call=2,proof=proof,outputs=[tensor('dst',[7,4,8])])
        returned=dict(kind='alias_module_return',frame=1,site='layer',call=999,base_sha256='a'*64,base_unchanged=True,outputs=[base])
        events.insert(3,start)
        pos=next(i for i,e in enumerate(events) if e['kind']=='attention_end' and e['boundary']=='writer')
        events.insert(pos+1,end)
        pos=next(i for i,e in enumerate(events) if e['kind']=='module_output')
        events.insert(pos,returned);events[pos+1]['outputs']=[base]
        events[pos+2]['inputs']['self']=[base]
        value.update(phase='fault',recipe_name='b3.row15.alias_write_loss',active_sites=['layer'],counts={'layer':[1,1,0]})
    for i,e in enumerate(events):e['sequence']=i
    value['pages'][0].update(next_cursor=len(events),total_events=len(events))
    return reseal(value)


class AliasJoinTests(unittest.TestCase):
    def test_baseline_and_private_write_reach_numeric_reader(self):
        for fault in (False,True):
            result=review(report(fault));self.assertEqual(len(result['calls']),1)
            self.assertEqual(result['calls'][0]['witness'] is not None,fault)
            self.assertFalse(result['qualification_granted'])

    def test_report_index_is_validated_once_and_tampered_page_still_refuses(self):
        from fault_injection.b3.contract_dataflow import DataflowIndex
        with patch('fault_injection.b3.attention_alias_join.DataflowIndex',wraps=DataflowIndex) as factory:
            review(report())
        self.assertEqual(factory.call_count,1)
        value=report();value['pages'][0]['events'][0]['scheduler_notices']=[{'r':9}]
        value['sha256']=fingerprint({k:v for k,v in value.items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'PAGE_SHA'):review(value)

    def test_forged_changed_base_missing_reader_or_private_return_refuse(self):
        for change in (
            lambda es:next(e for e in es if e['kind']=='alias_module_return').update(base_sha256='c'*64),
            lambda es:next(e for e in es if e['kind']=='alias_writer_end')['proof'].update(writer_calls=2),
            lambda es:next(e for e in es if e['kind']=='alias_writer_end').update(outputs=[tensor('base',[7,4,8])]),
            lambda es:next(e for e in es if e.get('name')=='aten::mul').update(schema='aten::sigmoid(Tensor self) -> Tensor',name='aten::sigmoid',overload=''),
            lambda es:next(e for e in es if e['kind']=='alias_writer_begin').update(site='other'),
            lambda es:next(e for e in es if e.get('schema')==EMPTY).update(schema=EMPTY.replace('empty','zeros')),
        ):
            value=report(True);change(value['pages'][0]['events'])
            with self.assertRaises(ValueError):review(reseal(value))

    def test_decode_requires_actual_cache_view_block_table_and_options(self):
        value=report();events=value['pages'][0]['events']
        for event in events:
            for values in list(event.get('inputs',{}).values())+[event.get('outputs',[])]:
                for t in values:
                    if t['shape'] and t['shape'][0]==7:t['shape'][0]=1
            if event['kind']=='attention_begin':
                event['metadata'].update(num_actual_tokens=1,actual_seq_lengths_q=[1],seq_lens_list=[8])
                event['cache']={k+'_cache':[tensor(k+'cache',[9,128,2,8])] for k in ('key','value')}
            if event.get('name')=='npu::npu_fused_infer_attention_score':
                event['actual_options'].update(actual_seq_lengths=[1],actual_seq_lengths_kv=[8])
                event['inputs'].update(key=[tensor('keycache',[9,128,16])],value=[tensor('valuecache',[9,128,16])],block_table=[tensor('pages',[1,72],'torch.int32')])
        events[0]['scheduler_notices']=[{'r':1}]
        self.assertEqual(review(reseal(value))['calls'][0]['valid_rows'],1)
        for change in (
            lambda e:e['inputs'].pop('block_table'),
            lambda e:e['inputs']['key'][0].update(storage_id='foreign'),
            lambda e:e['actual_options'].update(actual_seq_lengths_kv=[9]),
        ):
            bad=copy.deepcopy(value);op=next(e for e in bad['pages'][0]['events'] if e.get('name')=='npu::npu_fused_infer_attention_score');change(op)
            with self.assertRaises(ValueError):review(reseal(bad))

    def runtime(self,size):
        store=store_fixture(size);store.observe_failure('C11','NOT_OBSERVED');rpt=report()
        p=NS(last_report=rpt,role_sites=rpt['roles'],layouts=rpt['layouts'],sources={'layer':[]},refs=[],check_current=lambda **kw:None)
        r=NS(alias_contracts=p,contract_store=store,owner=None,in_step=False,rank=0,boot_id=store.boot_id,
            group=NS(members=tuple(range(size))),audit=lambda:dict(recovery_required=False,**{k:0 for k in ZERO}))
        r.exchange=lambda row:[dict(copy.deepcopy(row),rank=i) for i in r.group.members]
        return r

    def test_n_rank_only_c11_and_changed_source_revokes(self):
        for size in (1,2,4,8):
            r=self.runtime(size);before=copy.deepcopy(r.contract_store.bindings['C12'])
            with patch('fault_injection.b3.attention_alias_binding.current'):bind(r)
            self.assertEqual(r.contract_store.bindings['C11']['status'],'PASS')
            self.assertEqual(r.contract_store.bindings['C12'],before)
            def changed(**kw):raise ValueError('changed')
            r.alias_contracts.check_current=changed
            with self.assertRaisesRegex(ValueError,'changed'):check_bound(r)
            self.assertNotEqual(r.contract_store.bindings['C11']['status'],'PASS')

    def test_missing_duplicate_or_diverged_rank_refuses(self):
        for exchange in (lambda r:[r],lambda r:[r,r],lambda r:[r,dict(r,rank=1,frames='other')],lambda r:[r,dict(r,rank=1,reason='REFUSED')]):
            r=self.runtime(2);r.exchange=exchange
            with patch('fault_injection.b3.attention_alias_binding.current'):
                with self.assertRaisesRegex(ValueError,'ALL_RANK'):bind(r)
            self.assertNotEqual(r.contract_store.bindings['C11']['status'],'PASS')


if __name__=='__main__':unittest.main()
