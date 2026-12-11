import types
import copy
import unittest
from unittest.mock import patch
import torch
from test_native_lease_observer import native,Event
from test_native import add_norm
from fault_injection.b3.attention_contract_observer import AttentionObserver
from fault_injection.b3.native_row26_observer import Row26Calls
from fault_injection.b3.row26 import ResidualMode
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.native_row26_join import review


@torch.library.custom_op('native26_contract_test::npu_fused_infer_attention_score',mutates_args=())
def fia_op(value:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    return value.clone(),torch.zeros(1)


class Backend:
    num_heads=12;num_kv_heads=2;head_size=256;scale=0.0625
    def forward(self,query,attn_metadata):return self.forward_impl(query,attn_metadata)
    def forward_impl(self,query,attn_metadata):return fia_op(query)[0]


class Norm(torch.nn.Module):
    def __init__(self,runtime,backend):super().__init__();self.r=runtime;self.backend=backend;self.weight=torch.nn.Parameter(torch.ones(5120,dtype=torch.bfloat16),requires_grad=False)
    def forward(self,x,residual):
        if self.r.owner is None:return add_norm(x,residual)[0]
        proof=dict(site='layer.self_attn.attn',sequence=self.r.sequence,request_ids=self.r.request_ids,
            actual_tokens=2,tensor=self.backend.output.reshape(2,3072))
        with ResidualMode(self.r,'layer.self_attn.attn',proof,residual):return add_norm(x,residual)[0]


class Native26ObserverTests(unittest.TestCase):
    def exercise(self,fault):
        backend=Backend();site='layer.self_attn.attn'
        r=types.SimpleNamespace(native=native() if fault else None,native_config={},owner='owner' if fault else None,
            generation=1,in_step=True,sequence=1,request_ids=['p'],boot_id='boot',indices={site:0},
            counts=torch.zeros(1,3,dtype=torch.int64),failure=None)
        norm=Norm(r,backend);runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=[],req_id_to_index={}))
        r.modules={site:types.SimpleNamespace(impl=backend),'layer.self_attn':types.SimpleNamespace(num_heads=12,head_dim=256),
            'layer.post_attention_layernorm':norm}
        o=AttentionObserver(torch.nn.Module(),runner,rank=0)
        o.configure([(site,backend,'writer',backend.forward),(site,backend,'compute',backend.forward_impl)],())
        calls=Row26Calls(o,r,{site:norm},baseline=not fault);o.alias_profile=calls;o.native_operator_result=calls.operator;calls.install()
        residual=torch.full((2,5120),0.5,dtype=torch.bfloat16);before=residual.clone()
        with patch.object(torch,'npu',types.SimpleNamespace(Event=Event),create=True),patch('fault_injection.b3.native.factory',side_effect=lambda *a:native()):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':2}),),{}):
                runner.input_batch._req_ids=['p'];runner.input_batch.req_id_to_index={'p':0}
                backend.output=backend.forward(torch.full((2,12,256),2,dtype=torch.bfloat16),types.SimpleNamespace(num_actual_tokens=2))
                output=norm(torch.ones_like(residual),residual)
        o.remove();self.assertTrue(torch.equal(residual,before))
        return o,output
    def test_baseline_actual_fia_norm_and_private_native_probe(self):
        o,out=self.exercise(False);self.assertEqual(o.errors,[])
        self.assertTrue(torch.equal(out,torch.full_like(out,1.5)))
        event=next(e for e in o.events if e['kind']=='native26_norm_before')
        self.assertEqual(event['private_probe']['status'],'PRIVATE_NATIVE_ROUNDTRIP_PASSED')
    def test_existing_fault_path_actual_leases_and_restored_norm(self):
        o,out=self.exercise(True);self.assertEqual(o.errors,[])
        self.assertTrue(torch.equal(out[:,:3072],torch.full_like(out[:,:3072],3)))
        self.assertTrue(torch.equal(out[:,3072:],torch.full_like(out[:,3072:],1.5)))
        event=next(e for e in o.events if e['kind']=='native26_fault')
        self.assertEqual(len(event['lease_sequences']),6)

    def report(self,fault):
        o,_=self.exercise(fault)
        r=dict(schema='dcat.native-row26-contract.v2',geometries={'layer.self_attn.attn':dict(source_columns=3072,residual_columns=5120)},complete=not o.errors,errors=o.errors,phase='fault' if fault else 'baseline',
            roles={'attention.full_attention_backend':['layer.self_attn.attn']},
            pages=[o.page(c,256) for c in range(0,len(o.events),256)])
        r['sha256']=fingerprint(r)
        return r

    def test_actual_baseline_and_fault_chain_review(self):
        for fault in (False,True):
            result=review(self.report(fault))
            self.assertEqual(len(result['proofs']),1)
            if fault:self.assertEqual(result['proofs'][0]['native']['bytes'],2*5120*2)

    def test_old_report_supported_but_changed_geometry_rejected(self):
        report=self.report(False);del report['schema'];del report['geometries']
        report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
        self.assertEqual(len(review(report)['proofs']),1)
        for case in ('missing','width','extra','schema'):
            report=self.report(False)
            if case=='missing':report['geometries']={}
            if case=='width':report['geometries']['layer.self_attn.attn']['residual_columns']=4096
            if case=='extra':report['geometries']['foreign']=dict(source_columns=3072,residual_columns=5120)
            if case=='schema':report['schema']='unknown'
            report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
            with self.subTest(case=case),self.assertRaises(ValueError):review(report)

    def test_missing_consumer_and_changed_region_rejected(self):
        r=self.report(True)
        for kind in ('native26_norm_reader','native_lease'):
            broken=copy.deepcopy(r)
            page=broken['pages'][0]
            # A valid outer checksum cannot make an incomplete raw chain pass.
            key=next(k for k,v in page.items() if isinstance(v,list) and v and isinstance(v[0],dict) and 'kind' in v[0])
            page[key]=[e for e in page[key] if e['kind']!=kind]
            broken['sha256']=fingerprint({k:v for k,v in broken.items() if k!='sha256'})
            with self.assertRaises((ValueError,KeyError,IndexError)):review(broken)

    def test_tensor_metadata_must_match_separately_bound_geometry(self):
        for kind,field in (('native26_fia','tensor'),('native26_norm_before','target')):
            report=self.report(False)
            for page in report['pages']:
                for event in page['events']:
                    if event['kind']==kind:event[field][0]['shape'][1]//=2
                page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
            report['sha256']=fingerprint({k:v for k,v in report.items() if k!='sha256'})
            with self.assertRaisesRegex(ValueError,'TENSOR_GEOMETRY'):review(report)

    def test_actual_compute_rows_cannot_use_stale_or_wrong_request(self):
        for rows in (dict(status='OBSERVED',request_ids=[],request_to_row={}),
                     dict(status='OBSERVED',request_ids=['other'],request_to_row={'other':0}),
                     dict(status='OBSERVED',request_ids=['p'],request_to_row={'p':1})):
            r=self.report(False)
            for page in r['pages']:
                for e in page['events']:
                    if e['kind']=='attention_begin' and e['boundary']=='compute':e['rows']=rows
                page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
            r['sha256']=fingerprint({k:v for k,v in r.items() if k!='sha256'})
            with self.assertRaisesRegex(ValueError,'NATIVE26_ACTUAL_TOKEN_ROWS'):review(r)


if __name__=='__main__':unittest.main()
