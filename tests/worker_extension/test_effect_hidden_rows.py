import copy,unittest
from types import SimpleNamespace as NS
import torch
from tools.effect_raw_observer import ModelEffectObserver
from dcatpfi_tools.hidden_rows import normalized
from dcatpfi_tools.effect_recovery import review_recovery


class HiddenRows(unittest.TestCase):
    def collect(self,order,split=False,changed=False):
        requests={r:NS(prompt_token_ids=[i+10]*n,output_token_ids=[],mm_features=[],sampling_params=NS(logprobs=None))
            for i,(r,n) in enumerate((('a',2),('b',3)))}
        runner=NS(input_batch=NS(req_ids=[]),requests=requests)
        o=ModelEffectObserver(runner,owner='test',rank=0,request_hidden=True);o.begin('baseline')
        for ids in ([order] if not split else [[r] for r in order]):
            runner.input_batch.req_ids=ids
            parts=[torch.full((len(requests[r].prompt_token_ids),4),1. if r=='a' else 2.) for r in ids]
            if changed and 'b' in ids:parts[ids.index('b')][1,2]+=1
            value=torch.cat(parts);before=value.clone();o.hidden(None,(),value)
            self.assertTrue(torch.equal(value,before))
            logits=torch.tensor([[0.,1.] for _ in ids]);o.logits(None,(),logits)
            o.sample(None,(),NS(sampled_token_ids=logits.argmax(-1).reshape(-1,1)))
        phase=o.end();self.assertEqual(o.close()['retained_tensor_bytes'],0)
        return phase

    def test_full_values_equal_across_repacking_and_reordering(self):
        a=self.collect(['a','b']);b=self.collect(['b','a'],split=True)
        self.assertNotEqual(a['hidden_calls'],b['hidden_calls'])
        self.assertEqual(normalized(a['hidden_calls']),normalized(b['hidden_calls']))

    def test_one_changed_hidden_element_fails_even_when_logits_unchanged(self):
        a=self.collect(['a','b']);b=self.collect(['b','a'],changed=True)
        self.assertNotEqual(normalized(a['hidden_calls']),normalized(b['hidden_calls']))

    def test_missing_overlapping_incomplete_and_forged_slices_rejected(self):
        a=self.collect(['a','b'])['hidden_calls']
        edits=[lambda x:x[0]['request_tensors'].pop(),
               lambda x:x[0]['request_tensors'][1].update(offset=1),
               lambda x:x[0]['request_tensors'][1].update(count=2),
               lambda x:x[0]['request_tensors'][0]['tensors'][0].update(sha256=None),
               lambda x:x[0]['request_tensors'][0]['tensors'][0]['nonfinite'].update(nan=1)]
        for edit in edits:
            with self.subTest(edit=edit):
                bad=copy.deepcopy(a);edit(bad)
                with self.assertRaises(ValueError):normalized(bad)

    def test_no_padding_or_unproven_hidden_rows(self):
        runner=NS(input_batch=NS(req_ids=['a']),requests={'a':NS(prompt_token_ids=[1,2],output_token_ids=[],mm_features=[])})
        o=ModelEffectObserver(runner,owner='test',rank=0,request_hidden=True);o.begin('baseline')
        with self.assertRaisesRegex(ValueError,'FULL_HIDDEN_INTERVAL'):o.hidden(None,(),torch.zeros(3,4))
        o.close()

    def test_legacy_missing_request_slices_not_reinterpreted(self):
        a=self.collect(['a','b'])['hidden_calls'];b=self.collect(['b','a'],split=True)['hidden_calls']
        for c in a+b:c.pop('request_tensors')
        self.assertNotEqual(normalized(a),normalized(b))


if __name__=='__main__':unittest.main()
