import copy,unittest
import torch
from tools.nonfinite_effect import counts,validate,BoundaryObserver
from tools.product_effect_probe import compare,canonical
from test_product_effect_probe import response


class NonfiniteEvidence(unittest.TestCase):
    def rows(self):
        c=counts(torch.tensor([float('nan'),float('inf'),-float('inf'),1.]))
        return [dict(rank=r,first_nonfinite_boundary=[dict(step=0,module='actual',nonfinite=c)],
            logits=[[dict(nonfinite=c,finite=False)]]*4) for r in (0,1)]
    def test_counts_survive_strict_json_and_do_not_fabricate_probabilities(self):
        rows=self.rows();self.assertEqual(validate(rows,ranks=2,steps=4),24)
        canonical(rows)
        after=dict(choices=[dict(index=0,text='fault')],nonfinite_logits=dict(tp=2,max_tokens=4,ranks=rows))
        result=compare(response(),after)
        self.assertTrue(result['full_logits_changed']);self.assertIsNone(result['top5_changed'])
        self.assertFalse(result['exact'])
    def test_missing_rank_step_boundary_and_contradictions_refused(self):
        for mutation in ('rank','step','boundary','counts'):
            rows=copy.deepcopy(self.rows())
            if mutation=='rank':rows.pop()
            elif mutation=='step':rows[0]['logits'].pop()
            elif mutation=='boundary':rows[1]['first_nonfinite_boundary']=[]
            else:rows[0]['logits'][0][0]['nonfinite']['nan']=100
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):validate(rows,ranks=2,steps=4)
    def test_first_boundary_per_forward_and_hook_cleanup(self):
        model=torch.nn.Sequential(torch.nn.Identity(),torch.nn.Identity())
        observer=BoundaryObserver(model)
        model(torch.tensor([1.]));model(torch.tensor([float('nan')]))
        observer.close();model(torch.tensor([float('inf')]))
        self.assertEqual(len(observer.events),1);self.assertEqual(observer.events[0]['step'],1)
        self.assertEqual(observer.events[0]['module'],'0')
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))
