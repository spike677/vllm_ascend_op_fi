import copy
import unittest
from unittest.mock import patch
import test_pre_rope_observer as observer_fixture
from test_rope_contract_observer import OP
from test_kv_misdirect_join import seal
from fault_injection.b3 import pre_rope_join as join
from fault_injection.b3.pre_rope_sources import PINNED
from fault_injection.b3.environment import fingerprint


class PreRopeJoinTests(unittest.TestCase):
    def fixture(self,phase):
        events,errors,_,_=observer_fixture.PreRopeObserverTests().run_case(phase=='baseline');assert not errors
        key=events[1]['proof']['actual_key'];site='layer.3.attn'
        events.append(dict(kind='kv_backend_begin',frame=1,site=site,boundary='writer',call=11,
            expected_writer_sha256=[key['sha256'],'0'*64]))
        report=seal(dict(phase=phase,roles={'attention.full_attention_backend':[site]},
            pre_rope_sources=[dict(source_sha256=x) for x in PINNED.values()],
            recipe_name='b3.row14.key_integer_quant.token_pre',events=events))
        io=dict(calls=[dict(frame=1,site=site,step=['r','g',10,1],writer={'call':11},reader={'actual_cache_reader':True})])
        return report,io

    def reviewed(self,report,io):
        with patch.object(join,'FUSED',str(OP._schema)):return join.review(report,io)

    def test_live_reference_and_quantizer_join_requires_real_writer_and_cache_reader(self):
        for phase in ('baseline','fault'):
            r,i=self.fixture(phase);p=self.reviewed(r,i)
            self.assertEqual(len(p['proofs']),1);self.assertFalse(p['binding_granted'])
            self.assertFalse(p['qualification_granted'])

    def test_wrong_site_frame_input_reference_recipe_or_reader_rejects(self):
        for mutate in (
            lambda r,i:r['pages'][0]['events'][1].update(frame=2),
            lambda r,i:r['pages'][0]['events'][1]['quantization']['reference'].update(ptr=123),
            lambda r,i:r['pages'][0]['events'][2].update(expected_writer_sha256=['f'*64,'e'*64]),
            lambda r,i:r.update(recipe_name='b3.row14.key_integer_quant.head_pre'),
            lambda r,i:i['calls'][0]['reader'].update(actual_cache_reader=False),
            lambda r,i:r['pre_rope_sources'].pop(),
            lambda r,i:r['roles']['attention.full_attention_backend'].append('missing'),
            lambda r,i:r['pages'][0]['events'][0]['lookup'].update(verified=False)):
            r,i=self.fixture('fault');mutate(r,i);page=r['pages'][0]
            page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
            with self.assertRaises(ValueError):self.reviewed(r,i)
