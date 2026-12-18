"""The focused prefill schedule must never turn omissions into coverage."""
import unittest
from copy import deepcopy

from tools.service_validation import visual_cases as cases
from tools.service_validation.v41_batch_review import direct_selection,check_direct


class Tokenizer:
    def __init__(self,size=45):
        self.size=size
        self.prompts=[]

    def apply_chat_template(self,messages,enable_thinking):
        assert enable_thinking is False
        self.prompts.append(messages)
        return [42]*(self.size-1)+[len(self.prompts)]


class Direct(unittest.TestCase):
    def setUp(self):
        self.profile=dict(protocol='v41-batched-shared',model='v41',exercise=cases.DIRECT)
        self.catalogue=[dict(name=n,public='p.'+n.split('.')[-1]) for n in (*cases.DIRECT_NAMES,'another')]
        self.requests=cases.direct_inputs(Tokenizer())
        self.items=direct_selection(self.profile,self.catalogue)

    def test_exact_subset(self):
        self.assertEqual([c['name'] for c in self.items],list(cases.DIRECT_NAMES))
        self.assertEqual(direct_selection({},self.catalogue),self.catalogue)
        for bad in (dict(protocol='v41-batched-routed'),dict(exercise=''),dict(model='q4')):
            with self.assertRaises(ValueError):
                direct_selection({**self.profile,**bad},self.catalogue)
        for bad in (self.catalogue[1:],self.catalogue*2):
            with self.assertRaises(ValueError):
                direct_selection(self.profile,bad)

    def test_routed_limited_to_previous(self):
        from tools.service_validation.visual_cases import ROUTED_DIRECT
        spec=dict(self.profile,protocol='v41-batched-routed',exercise=ROUTED_DIRECT)
        self.assertEqual(direct_selection(spec,self.catalogue),self.items[:1])
        with self.assertRaises(ValueError):
            direct_selection(dict(spec,protocol='v41-batched-shared'),self.catalogue)
        def doc(k):
            i=int(k[-1]) if '-wave-' in k else 0
            return [dict(index=x,input_sha256=self.requests[x]['input_sha256'],
                         response=dict(prompt_token_ids=self.requests[x]['ids'],usage=dict(prompt_tokens=45)))
                    for x in cases.routed_samples()[i]]
        check_direct(doc,self.requests,self.items[:1],routed=True)
        with self.assertRaises(ValueError):
            check_direct(doc,self.requests,self.items[:1])

    def test_tokenizer(self):
        for n in (1,129):
            with self.assertRaises(ValueError):
                cases.direct_inputs(Tokenizer(n))
        self.assertEqual(len(cases.direct_inputs(Tokenizer(128))),7)

    def test_all_waves_and_stages(self):
        def doc(label):
            wave=int(label[-1]) if '-wave-' in label else 0
            out=[]
            for i in cases.ep_shared_samples()[wave]:
                x=self.requests[i]
                out.append(dict(index=i,input_sha256=x['input_sha256'],
                                response=dict(prompt_token_ids=x['ids'],usage=dict(prompt_tokens=45))))
            return deepcopy(out)
        check_direct(doc,self.requests,self.items)
        for phase in ('base','wave-1','wave-3','restored'):
            def changed(k):
                batch=doc(k)
                if k=='cfe-scale_transfer_corruption-'+phase:
                    batch[-1]['response']['prompt_token_ids'][3]+=1
                return batch
            with self.assertRaises(ValueError):
                check_direct(changed,self.requests,self.items)
        swapped=deepcopy(self.requests)
        swapped.reverse()
        with self.assertRaises(ValueError):
            check_direct(doc,swapped,self.items)
