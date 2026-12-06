import concurrent.futures,threading,types,unittest
from unittest.mock import patch
import torch
from fault_injection.b3.row26 import FIACapture,ResidualMode,maximum_rows,prepare
from test_native import runtime,add_norm,paged


def proof(r,source,**changes):
    return dict(dict(tensor=source,site='s',sequence=r.sequence,request_ids=list(r.request_ids),actual_tokens=source.shape[0]),**changes)


def context():
    r=runtime();r.sequence=4;r.request_ids=['request-a'];r.native_fia_sources={}
    return r


class Row26Tests(unittest.TestCase):
    def test_whole_region_supports_more_than_128_rows_and_restores_all_columns(self):
        r=context();rows=129
        source=torch.arange(rows*3072).reshape(rows,3072).to(torch.bfloat16)
        residual=torch.arange(rows*5120).reshape(rows,5120).remainder(500).to(torch.bfloat16)
        before=residual.clone();x=torch.zeros_like(residual)
        with ResidualMode(r,'s',proof(r,source),residual):out,_=add_norm(x,residual)
        self.assertTrue(torch.equal(out[:,:3072],source))
        self.assertTrue(torch.equal(out[:,3072:].view(torch.int16),before[:,3072:].view(torch.int16)))
        self.assertTrue(torch.equal(residual.view(torch.int16),before.view(torch.int16)))
        self.assertEqual(r.counts.tolist(),[[1,1,0]]);self.assertEqual(r.native.count(),0)
        self.assertEqual(r.native.copy_count,2) # two 1MiB chunks, NOT 129 row bindings

    def test_token_metadata_is_from_bound_backend_arguments(self):
        r=context();data=torch.ones((3,12,256),dtype=torch.bfloat16)
        def backend(query,attn_metadata):pass
        meta=types.SimpleNamespace(num_actual_tokens=3)
        with FIACapture(r,'s',backend,(data,),{'attn_metadata':meta}):out,_=paged(data,torch.tensor([[0]]))
        p=r.native_fia_sources['s'];self.assertEqual(p['actual_tokens'],3)
        self.assertEqual(p['tensor'].shape,(3,3072));self.assertEqual(p['sequence'],4)
        self.assertTrue(torch.equal(p['tensor'],out.reshape(3,3072)))

    def test_row_layer_step_and_budget_rejections_precede_native_write(self):
        self.assertEqual(maximum_rows(),3276)
        for reason in ('row_count','metadata_missing','other_layer','old_step','budget','active_lease'):
            with self.subTest(reason=reason):
                r=context();n=3277 if reason=='budget' else 2
                residual=torch.full((n,5120),7,dtype=torch.bfloat16);before=residual.clone()
                source=torch.ones((n,3072),dtype=torch.bfloat16);p=proof(r,source)
                if reason=='row_count':p['tensor']=source[:1]
                if reason=='metadata_missing':p['actual_tokens']=None
                if reason=='other_layer':p['site']='different'
                if reason=='old_step':p['sequence']=3
                if reason=='active_lease':r.native.acquire(torch.zeros(1,dtype=torch.bfloat16))
                count=r.native.count()
                with ResidualMode(r,'s',p,residual):out,_=add_norm(torch.zeros_like(residual),residual)
                self.assertEqual(r.native.copy_count,0);self.assertEqual(r.native.count(),count)
                self.assertTrue(torch.equal(out,before));self.assertTrue(torch.equal(residual,before))
                self.assertEqual(r.counts.tolist(),[[0,0,1]]);self.assertIsNotNone(r.failure)

    def test_two_rank_different_sources_and_one_rank_rejection_reach_same_control_boundary(self):
        # The unmodified Runtime execute wrapper exchanges failures after forward.
        # Both paths must produce a legal value and arrive at that boundary once.
        for rejected in (None,1):
            barrier=threading.Barrier(2,timeout=5);states=[None,None]
            def rank(i):
                r=context();source=torch.full((2,3072),i+3,dtype=torch.bfloat16)
                residual=torch.full((2,5120),9,dtype=torch.bfloat16);before=residual.clone()
                p=proof(r,source,site='other' if i==rejected else 's')
                with ResidualMode(r,'s',p,residual):out,_=add_norm(torch.zeros_like(residual),residual)
                states[i]=r.failure;barrier.wait()
                return dict(failed=any(states),restored=torch.equal(residual,before),leases=r.native.count(),value=out[0,0].item())
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                futures=[pool.submit(rank,i) for i in range(2)];results=[f.result(timeout=10) for f in futures]
            self.assertEqual([r['failed'] for r in results],[rejected is not None]*2)
            self.assertTrue(all(r['restored'] and r['leases']==0 for r in results))
            if rejected is None:self.assertEqual([r['value'] for r in results],[3,4])


if __name__=='__main__':unittest.main()
