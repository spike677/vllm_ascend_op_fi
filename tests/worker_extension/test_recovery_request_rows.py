import copy,unittest
from types import SimpleNamespace as N
import torch
from recovery_request_rows import RequestRows,normalized
from public_trace import validate_batch,equivalent,verify
from fault_injection.sites.mla28 import fingerprint

NORMAL=[[(0,0)],[(0,1)]+[(i,0) for i in range(1,8)],[(0,2)]+[(i,1) for i in range(1,8)],[(0,3)]+[(i,2) for i in range(1,8)],[(i,3) for i in range(1,8)]]
STAGGERED=[[(0,0)],[(0,1)]+[(i,0) for i in range(1,6)],[(0,2)]+[(i,1) for i in range(1,6)]+[(6,0),(7,0)],[(0,3)]+[(i,2) for i in range(1,6)]+[(6,1),(7,1)],[(i,3) for i in range(1,6)]+[(6,2),(7,2)],[(6,3),(7,3)]]

def fixture(schedule,phase):
    runner=N(input_batch=N(req_ids=[]),requests={});observer=RequestRows(runner)
    trace=dict(hidden=[],logits=[])
    def rec(t):return dict(shape=list(t.shape),dtype=str(t.dtype),sha256=fingerprint(t),finite=True)
    for call in schedule:
        runner.input_batch.req_ids=[phase+str(i) for i,pos in call]
        runner.requests={phase+str(i):N(prompt_token_ids=[i+1]*(3+i),output_token_ids=list(range(pos)),mm_features=[]) for i,pos in call}
        hidden=torch.cat([torch.arange((3+i if pos==0 else 1)*3).reshape(-1,3).float()+i*100+pos for i,pos in call])
        logits=torch.cat([torch.full((1,8),i*100+pos,dtype=torch.float32) for i,pos in call])
        observer.observe('hidden',[hidden]);observer.observe('logits',[logits])
        trace['hidden'].append([rec(hidden)]);trace['logits'].append([rec(logits)])
    trace['request_rows']=observer.finish()
    return [dict(copy.deepcopy(trace),rank=r,pid=r+1) for r in (0,1)]


class RequestRecovery(unittest.TestCase):
    def test_actual_request_slices_preserve_all_32_positions_across_packing(self):
        a,b=fixture(NORMAL,'normal'),fixture(STAGGERED,'off')
        self.assertEqual(validate_batch(a),5);self.assertEqual(validate_batch(b),6)
        self.assertNotEqual(a,b);self.assertEqual(normalized(a),normalized(b))
        self.assertTrue(equivalent(a,b,batched=True))
        self.assertTrue(verify(dict(request_mode='B8_REQUEST_LIST',steps=5,warmup=[a,a],normal=a,off=b,health=a)))
        b[1]['request_rows'][13]['hidden'][0]['sha256']='f'*64
        self.assertFalse(equivalent(a,b,batched=True))
        with self.assertRaisesRegex(ValueError,'NOT_EXACT'):verify(dict(request_mode='B8_REQUEST_LIST',steps=5,warmup=[a,a],normal=a,off=b,health=a))

    def test_missing_rows_overlap_wrong_request_and_hash_are_refused(self):
        for kind in ('missing','overlap','request','hash'):
            a=fixture(STAGGERED,'test');row=a[0]['request_rows'][2]
            if kind=='missing':a[0]['request_rows'].pop()
            elif kind=='overlap':row['offset']=0
            elif kind=='request':row['request_id']='foreign'
            else:row['hidden'][0].pop('sha256')
            with self.subTest(kind=kind),self.assertRaises(ValueError):normalized(a)

    def test_chunk_padding_and_hidden_logits_join_are_not_guessed(self):
        runner=N(input_batch=N(req_ids=['r']),requests={'r':N(prompt_token_ids=[1,2,3],output_token_ids=[],mm_features=[])})
        observer=RequestRows(runner)
        with self.assertRaisesRegex(ValueError,'INTERVALS_UNPROVEN'):observer.observe('hidden',[torch.zeros(4,3)])
        observer.observe('hidden',[torch.zeros(3,3)])
        runner.requests['r'].output_token_ids=[4]
        with self.assertRaisesRegex(ValueError,'JOIN_CHANGED'):observer.observe('logits',[torch.zeros(1,8)])
