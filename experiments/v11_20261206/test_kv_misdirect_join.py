import copy
import unittest
from test_kv_writer_fragment import fixture as writer_fixture
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.kv_misdirect_fragment import destination,postwrite
from fault_injection.b3.kv_misdirect_join import review
from fault_injection.b3.kv_misdirect_sources import collect


def seal(report):
    es=report.pop('events');p=dict(complete=True,truncated=False,errors=[],active_frames=0,cursor=0,
        next_cursor=len(es),total_events=len(es),capture_id='cpu-fixture',rank=0,events=es)
    for i,e in enumerate(es):e['sequence']=i
    p['sha256']=fingerprint(p);report['pages']=[p];return report


def fixture(phase):
    _,begin,end=writer_fixture();mapping=begin['mapping'];old=['1'*64,'2'*64];new=['3'*64,'4'*64];dest=['5'*64,'6'*64]
    report=dict(phase=phase,roles={'attention.full_attention_backend':['layer.3']},misdirect_sources=collect()[1],
        recipe_name='b3.row40.kv_misdirect.in_block')
    io={'calls':[dict(frame=1,site='layer.3',mapping=mapping,writer={'call':9},reader={'actual_cache_reader':True})]}
    if phase=='baseline':
        rows={}
        for relation,dst in (('in_block',16),('cross_block',36)):
            rows[relation]=dict(destination_proof=destination(mapping,[],relation,17,dst),old_source=old,
                intended_source=new,correct_destination=dest,mutation_performed=False)
        end['misdirect_baseline']=rows;report['events']=[begin,end]
    else:
        p=destination(mapping,[],'in_block',17,16)
        event=dict(kind='kv_misdirect_result',frame=1,site='layer.3',notice=copy.deepcopy(begin['notice']),
            writer_begin=0,writer_end=1,destination_proof=p,bytes_proof=postwrite(p,old,new,dest,old,new,new,dest))
        reader=copy.deepcopy(begin);reader.update(boundary='reader',call=10)
        report['events']=[begin,end,event,reader]
    return seal(report),io


class KVMisdirectJoinTests(unittest.TestCase):
    def test_baseline_private_proposal_and_fault_actual_write_are_distinct(self):
        for phase in ('baseline','fault'):
            result=review(*fixture(phase));self.assertEqual(result['phase'],phase)
            self.assertFalse(result['binding_granted']);self.assertFalse(result['qualification_granted'])

    def test_wrong_relation_generation_write_or_consumer_refuses(self):
        for mutate in (lambda r,i:r.update(recipe_name='b3.row40.kv_misdirect.cross_block'),
                lambda r,i:r['pages'][0]['events'][2]['notice'].update(request_generation='foreign'),
                lambda r,i:r['pages'][0]['events'][2]['bytes_proof'].update(actual_source=['f'*64,'e'*64]),
                lambda r,i:i['calls'][0]['reader'].update(actual_cache_reader=False),
                lambda r,i:r['misdirect_sources'].pop(),
                lambda r,i:r['roles']['attention.full_attention_backend'].append('missing')):
            r,i=fixture('fault');mutate(r,i);p=r['pages'][0];p['sha256']=fingerprint({k:v for k,v in p.items() if k!='sha256'})
            with self.assertRaises(ValueError):review(r,i)

    def test_missing_cross_block_baseline_is_not_bound(self):
        r,i=fixture('baseline');rows=r['pages'][0]['events'][1]['misdirect_baseline'];rows.pop('cross_block')
        p=r['pages'][0];p['sha256']=fingerprint({k:v for k,v in p.items() if k!='sha256'})
        with self.assertRaises(ValueError):review(r,i)
