import copy
import types
import unittest
from unittest.mock import patch
import torch
from fault_injection.b3.logits_contract_observer import LogitsObserver,GATHER,SCHEMAS
from fault_injection.b3.logits_contract_join import review_pages
from fault_injection.b3.environment import fingerprint

LIB=torch.library.Library('dcat_logits_contract_test','DEF')
LIB.define(GATHER.replace('vllm::all_gather','gather'))
LIB.impl('gather',lambda t,dim,size,group:torch.cat([t]*size,dim=dim),'CPU')
GATHER_OP=torch.ops.dcat_logits_contract_test.gather.default

class Scheme:
    def apply(self,layer,x,bias=None):return torch.nn.functional.linear(x,layer.weight,bias)
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.head=torch.nn.Linear(4,8,bias=False);self.head.requires_grad_(False)
        self.head.quant_method=Scheme()
    def compute_logits(self,x):
        local=self.head.quant_method.apply(self.head,x)
        return GATHER_OP(local,1,2,'cpu-tp-group')
class Runner:
    def __init__(self):self.input_batch=types.SimpleNamespace(_req_ids=['r'],req_id_to_index={'r':0})
    def _sample(self,logits,spec_decode_metadata=None):
        torch.log_softmax(logits,-1)
        return logits.float().argmax(dim=-1)


def capture():
    model=Model();runner=Runner();x=torch.arange(4,dtype=torch.float32).reshape(1,4)
    expected=model.compute_logits(x);expected_tokens=runner._sample(expected)
    o=LogitsObserver(model,runner,rank=0);o.install_boundaries('head',model.head,[])
    with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'r':4}),),{}):out=model.compute_logits(x)
    with o.scope('sample_tokens',(),{}):tokens=runner._sample(out)
    o.remove()
    assert torch.equal(out,expected) and torch.equal(tokens,expected_tokens)
    assert 'compute_logits' not in vars(model) and '_sample' not in vars(runner) and 'apply' not in vars(model.head.quant_method)
    return [o.page(0,256)]


class LogitsContractObserverTests(unittest.TestCase):
    def setUp(self):
        self.patches=[patch('fault_injection.b3.logits_contract_observer.SCHEMAS',tuple(s for s in SCHEMAS if s!=GATHER)+(str(GATHER_OP._schema),)),
            patch('fault_injection.b3.logits_contract_join.GATHER',str(GATHER_OP._schema))]
        for p in self.patches:p.start();self.addCleanup(p.stop)
        self.group=dict(members=[3,7],unique_name='cpu-tp-group');self.vocab=dict(weight_rows=8,org_vocab_size=16)
    def test_actual_head_and_sampler_preserve_outputs_and_method_identity(self):
        proof=review_pages(capture(),self.group,self.vocab)
        self.assertEqual(len(proof['heads']),1);self.assertEqual(len(proof['samples']),1)
        self.assertEqual(proof['heads'][0]['group']['members'],[3,7])
    def test_wrong_group_or_sampler_previous_frame_refused(self):
        pages=capture()
        with self.assertRaisesRegex(ValueError,'TP_GATHER_GROUP'):review_pages(pages,dict(self.group,unique_name='other'),self.vocab)
        bad=copy.deepcopy(pages)
        for e in bad[0]['events']:
            if e['kind']=='frame_begin' and e['boundary']=='sample_tokens':e['preceding_execute_frame']=99
        bad[0]['sha256']=fingerprint({k:v for k,v in bad[0].items() if k!='sha256'})
        with self.assertRaisesRegex(ValueError,'SINGLE_SAMPLER_FRAME'):review_pages(bad,self.group,self.vocab)
    def test_missing_sampler_input_and_row_mismatch_refused(self):
        pages=capture()
        for mutation in ('input','rows'):
            bad=copy.deepcopy(pages)
            for e in bad[0]['events']:
                if e.get('boundary')=='sampler_input':
                    if mutation=='input':e['outputs'][0]['storage_id']='unrelated-tensor'
                    else:e['rows']['request_ids']=['other']
            bad[0]['sha256']=fingerprint({k:v for k,v in bad[0].items() if k!='sha256'})
            with self.assertRaises(ValueError):review_pages(bad,self.group,self.vocab)
    def test_foreign_wrapper_preserved(self):
        m=Model();r=Runner();foreign=lambda x:x;m.compute_logits=foreign;o=LogitsObserver(m,r,rank=0)
        try:
            with self.assertRaisesRegex(ValueError,'FOREIGN_METHOD'):o.install_boundaries('head',m.head,[])
        finally:o.remove()
        self.assertIs(m.compute_logits,foreign)
    def test_real_headmode_private_result_is_the_gather_input(self):
        from fault_injection.b3.matmul import HeadMode
        m=Model();m.head=torch.nn.Linear(32,8,bias=False,dtype=torch.bfloat16);m.head.requires_grad_(False)
        m.head.quant_method=Scheme();r=Runner();o=LogitsObserver(m,r,rank=0)
        o.install_boundaries('head',m.head,[])
        runtime=types.SimpleNamespace(acceptance_trace=None,indices={'head':0},counts=torch.zeros((1,3)),pending={})
        with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'r':4}),),{}):
            with HeadMode(runtime,'head',m.head):out=m.compute_logits(torch.ones(1,32,dtype=torch.bfloat16))
        with o.scope('sample_tokens',(),{}):r._sample(out)
        o.remove();proof=review_pages([o.page(0,256)],self.group,self.vocab,kind='matmul')
        self.assertEqual(len(proof['heads']),1);self.assertEqual(runtime.counts[0,0],1)

if __name__=='__main__':unittest.main()
