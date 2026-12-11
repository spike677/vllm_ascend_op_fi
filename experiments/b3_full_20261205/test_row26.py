import concurrent.futures,threading,types,unittest
from unittest.mock import patch
import torch
from fault_injection.b3.row26 import FIACapture,ResidualMode,maximum_rows,prepare
from test_native import runtime,add_norm,paged


def proof(r,source,**changes):
    return dict(dict(tensor=source,site='layer.self_attn.attn',sequence=r.sequence,request_ids=list(r.request_ids),actual_tokens=source.shape[0]),**changes)


def context(heads=12,head=256,width=5120):
    r=runtime();r.sequence=4;r.request_ids=['request-a'];r.native_fia_sources={}
    r.indices={'layer.self_attn.attn':0}
    r.modules={'layer.self_attn.attn':types.SimpleNamespace(impl=types.SimpleNamespace(num_heads=heads,head_size=head)),
        'layer.self_attn':types.SimpleNamespace(num_heads=heads,head_dim=head),
        'layer.post_attention_layernorm':types.SimpleNamespace(weight=torch.ones(width,dtype=torch.bfloat16))}
    return r


class Row26Tests(unittest.TestCase):
    def test_whole_region_supports_more_than_128_rows_and_restores_all_columns(self):
        r=context();rows=129
        source=torch.arange(rows*3072).reshape(rows,3072).to(torch.bfloat16)
        residual=torch.arange(rows*5120).reshape(rows,5120).remainder(500).to(torch.bfloat16)
        before=residual.clone();x=torch.zeros_like(residual)
        with ResidualMode(r,'layer.self_attn.attn',proof(r,source),residual):out,_=add_norm(x,residual)
        self.assertTrue(torch.equal(out[:,:3072],source))
        self.assertTrue(torch.equal(out[:,3072:].view(torch.int16),before[:,3072:].view(torch.int16)))
        self.assertTrue(torch.equal(residual.view(torch.int16),before.view(torch.int16)))
        self.assertEqual(r.counts.tolist(),[[1,1,0]]);self.assertEqual(r.native.count(),0)
        self.assertEqual(r.native.copy_count,2) # two 1MiB chunks, NOT 129 row bindings

    def test_effect_records_native_written_operand_after_exact_restore(self):
        from fault_injection.b3.effect_changes import EffectChanges
        site='layer.self_attn.attn'
        for value in (3,7):
            r=context(2,4,12);r.effect_changes=EffectChanges()
            source=torch.full((2,8),value,dtype=torch.bfloat16)
            residual=torch.full((2,12),7,dtype=torch.bfloat16);before=residual.clone()
            mode=ResidualMode(r,site,proof(r,source),residual)
            with mode:out,_=add_norm(torch.zeros_like(residual),residual)
            row=r.effect_changes.report(site)[0]
            self.assertEqual(mode.calls,1);self.assertEqual(r.native.copy_count,1)
            self.assertEqual(row['calls'],1);self.assertEqual(row['elements'],24)
            self.assertEqual(row['changed_elements'],16 if value==3 else 0)
            self.assertTrue(torch.equal(out[:,:8],source))
            self.assertTrue(torch.equal(out[:,8:],before[:,8:]))
            self.assertTrue(torch.equal(residual.view(torch.int16),before.view(torch.int16)))
            self.assertEqual(r.native.count(),0)

    def test_effect_collection_failure_cannot_skip_native_restore(self):
        from fault_injection.b3.effect_changes import EffectChanges
        r=context(2,4,12);r.effect_changes=EffectChanges()
        source=torch.full((2,8),3,dtype=torch.bfloat16)
        residual=torch.full((2,12),7,dtype=torch.bfloat16);before=residual.clone()
        with patch.object(r.effect_changes,'observe',side_effect=ValueError('COLLECTOR_FAILURE')):
            with self.assertRaisesRegex(ValueError,'COLLECTOR_FAILURE'):
                with ResidualMode(r,'layer.self_attn.attn',proof(r,source),residual):
                    add_norm(torch.zeros_like(residual),residual)
        self.assertTrue(torch.equal(residual.view(torch.int16),before.view(torch.int16)))
        self.assertEqual(r.native.count(),0)

    def test_actual_geometry_prefix_and_budget(self):
        for heads,head,width in ((6,256,5120),(8,128,2048),(8,256,2048),(3,128,768)):
            with self.subTest(heads=heads,head=head,width=width):
                r=context(heads,head,width);source=torch.full((3,heads*head),3,dtype=torch.bfloat16)
                residual=torch.full((3,width),7,dtype=torch.bfloat16);before=residual.clone()
                with ResidualMode(r,'layer.self_attn.attn',proof(r,source),residual):out,_=add_norm(torch.zeros_like(residual),residual)
                self.assertTrue(torch.equal(out[:,:heads*head],source))
                self.assertTrue(torch.equal(out[:,heads*head:],before[:,heads*head:]))
                self.assertTrue(torch.equal(residual.view(torch.int16),before.view(torch.int16)))
                self.assertEqual(r.counts.tolist(),[[1,1,0]]);self.assertEqual(r.native.count(),0)
                self.assertEqual(maximum_rows(width),(32<<20)//(width*2))

    def test_unknown_mismatched_and_oversized_geometry_no_write(self):
        for case in ('missing','parent','oversized','source','target'):
            r=context(4,128,1024);source=torch.ones((2,512),dtype=torch.bfloat16);target=torch.ones((2,1024),dtype=torch.bfloat16)
            if case=='missing':del r.modules['layer.self_attn.attn'].impl.head_size
            if case=='parent':r.modules['layer.self_attn'].num_heads=8
            if case=='oversized':r.modules['layer.post_attention_layernorm'].weight=torch.ones(256,dtype=torch.bfloat16)
            if case=='source':source=source[:,:256]
            if case=='target':target=target[:,:512].contiguous()
            before=target.clone()
            with self.subTest(case=case),self.assertRaises(ValueError):prepare(r,'layer.self_attn.attn',proof(r,source),target)
            self.assertEqual(r.native.copy_count,0);self.assertTrue(torch.equal(target,before))

    def test_token_metadata_is_from_bound_backend_arguments(self):
        r=context();data=torch.ones((3,12,256),dtype=torch.bfloat16)
        def backend(query,attn_metadata):pass
        meta=types.SimpleNamespace(num_actual_tokens=3)
        with FIACapture(r,'layer.self_attn.attn',backend,(data,),{'attn_metadata':meta}):out,_=paged(data,torch.tensor([[0]]))
        p=r.native_fia_sources['layer.self_attn.attn'];self.assertEqual(p['actual_tokens'],3)
        self.assertEqual(p['tensor'].shape,(3,3072));self.assertEqual(p['sequence'],4)
        self.assertTrue(torch.equal(p['tensor'],out.reshape(3,3072)))

    def test_row_layer_step_and_budget_rejections_precede_native_write(self):
        self.assertEqual(maximum_rows(5120),3276)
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
                with ResidualMode(r,'layer.self_attn.attn',p,residual):out,_=add_norm(torch.zeros_like(residual),residual)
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
                p=proof(r,source,site='other' if i==rejected else 'layer.self_attn.attn')
                with ResidualMode(r,'layer.self_attn.attn',p,residual):out,_=add_norm(torch.zeros_like(residual),residual)
                states[i]=r.failure;barrier.wait()
                return dict(failed=any(states),restored=torch.equal(residual,before),leases=r.native.count(),value=out[0,0].item())
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                futures=[pool.submit(rank,i) for i in range(2)];results=[f.result(timeout=10) for f in futures]
            self.assertEqual([r['failed'] for r in results],[rejected is not None]*2)
            self.assertTrue(all(r['restored'] and r['leases']==0 for r in results))
            if rejected is None:self.assertEqual([r['value'] for r in results],[3,4])


if __name__=='__main__':unittest.main()
