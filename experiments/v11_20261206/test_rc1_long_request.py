import copy,unittest
from rc1_long_request import usage,position,prove

class LongRequestTests(unittest.TestCase):
    def fixture(self):
        base=dict(request=dict(prompt='identical',max_tokens=4,temperature=0,seed=42,request_id='base'),response=dict(usage=dict(prompt_tokens=4670)))
        fault=copy.deepcopy(base);fault['request']['request_id']='fault';fault['response']=dict(status='NONFINITE_RESULT',fault=dict(code='INJECTED_NONFINITE_LOGITS',injection_attribution='PROVEN'))
        event=dict(request_ids=['cmpl-fault-0-one'],counts=dict(eligible=1,applied=1,consumed=1,restored=1,failed=0),block_relation='cross_block',role='retained_old_source',pages=[[0,7],[0,6],[0,5],[0,1]],allocation_block_size=1536,source_slot=1597)
        trace=dict(pages={r:[dict(events=[copy.deepcopy(event)])] for r in (0,1)})
        return fault,base,trace

    def test_actual_captured_page_mapping_and_finite_usage(self):
        f,b,t=self.fixture();self.assertEqual(position(t['pages'][0][0]['events'][0]),4669)
        self.assertEqual(usage(b),4670);self.assertEqual(prove(f,b,t,[0,1])['prompt_tokens'],4670)

    def test_no_blanket_nonfinite_exception(self):
        f,b,t=self.fixture();f['response']['fault']['injection_attribution']='UNKNOWN'
        with self.assertRaises(ValueError):prove(f,b,t,[0,1])
        f,b,t=self.fixture();f['response']['usage']=dict(prompt_tokens=0)
        with self.assertRaises(ValueError):prove(f,b,t,[0,1])

    def test_wrong_request_rank_position_or_restore_rejected(self):
        for case in ('prompt','rank','position','restored','short','unknown_page','ambiguous','request'):
            f,b,t=self.fixture();e=t['pages'][1][0]['events'][0]
            if case=='prompt':f['request']['prompt']='different'
            elif case=='rank':del t['pages'][1]
            elif case=='position':e['source_slot']+=1
            elif case=='restored':e['counts']['restored']=0
            elif case=='short':b['response']['usage']['prompt_tokens']=4096
            elif case=='unknown_page':e['source_slot']=99*1536
            elif case=='ambiguous':e['pages']+=[[1,1]]
            else:e['request_ids']=['cmpl-another-0-one']
            with self.subTest(case=case),self.assertRaises(ValueError):prove(f,b,t,[0,1])

    def test_decode_extent_cannot_exceed_actual_request(self):
        f,b,t=self.fixture()
        for rank in (0,1):
            e=copy.deepcopy(t['pages'][rank][0]['events'][0]);e['source_slot']+=4;t['pages'][rank][0]['events'].append(e)
        with self.assertRaisesRegex(ValueError,'ACTUAL_POSITION_MISMATCH'):prove(f,b,t,[0,1])

if __name__=='__main__':unittest.main()
