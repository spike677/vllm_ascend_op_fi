"""Off-repo regression for declared direct, weighted, and carried edges."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS

import torch

from fault_injection.environment import classify_soc
from fault_injection.b3 import service_model_manifest as model
from fault_injection.b3.bindings import adapters,declarations
from fault_injection.b3.bindings.rms import normalized,parameters
from fault_injection.b3.bindings.outputs import check_softcap
from fault_injection.b3.bindings.paged import Paged
from fault_injection.b3.quant_squeeze import Span
from tools.model_manifest.draft import draft,review


class Standard(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.cfg=dict(model_type='other',architectures=['OtherForCausalLM'],torch_dtype='bfloat16',
                      hidden_size=512,intermediate_size=1536,vocab_size=4096,
                      num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=1,
                      rms_norm_eps=1e-6,rope_theta=500000)
        self.write('config.json',self.cfg)

    def write(self,name,value):
        (self.folder/name).write_text(json.dumps(value),encoding='utf8')

    def build(self):
        doc,r=draft(self.folder,profile='alternate')
        self.assertTrue(r['valid'],r['errors'])
        r=review(model.encode(doc),folder=self.folder)
        self.assertTrue(r['valid'],r['errors'])
        self.assertEqual(len(r['roles']),18)
        self.assertEqual(len(doc['projection']['families']),4)
        self.assertEqual(doc['layer_roles']['layer_types'],{'full_attention':'rotary'})
        roles=doc['layer_roles']['roles']
        self.assertEqual(roles['norm']['adapters'],['weighted_rms_norm'])
        self.assertEqual(roles['attention_key_mass']['adapters'],['direct_attention_denominator'])
        self.assertEqual(roles['projection_output']['adapters'],['nonfinite_head'])
        return doc

    def test_plain_geometry_no_special_features(self):
        doc=self.build()
        g=doc['projection']['geometry']
        self.assertEqual(g['head_dim'],128)
        for k in declarations.OPTIONAL:
            self.assertIsNone(g.pop(k,None))
        adapters.validate_roles(doc)
        declarations.verify_model(doc,NS(hf_text_config=NS(**self.cfg),model=self.folder))
        for k in declarations.OPTIONAL:
            with self.subTest(k=k),self.assertRaisesRegex(ValueError,'MODEL_GEOMETRY'):
                declarations.verify_model(doc,NS(hf_text_config=NS(**self.cfg,**{k:42}),model=self.folder))
        g['final_logit_softcapping']=20.
        with self.assertRaisesRegex(ValueError,'HEAD_SOFTCAP'):
            adapters.validate_roles(doc)

    def test_quantized_packed_and_split_checkpoint(self):
        q,index={},{}
        for i in range(2):
            for kind,parts in [('self_attn','q k v o'),('mlp','up gate down')]:
                for part in parts.split():
                    path=f'model.layers.{i}.{kind}.{part}_proj.'
                    q[path+'weight']='W8A8_DYNAMIC'
                    for k in ('weight','weight_scale','weight_offset'):
                        index[path+k]='w.safetensors'
        self.write('quant_model_description.json',q)
        self.write('model.safetensors.index.json',dict(weight_map=index))
        self.assertEqual(len(self.build()['projection']['binding_groups']),2)
        del q['model.layers.0.self_attn.v_proj.weight']
        self.write('quant_model_description.json',q)
        self.assertFalse(draft(self.folder)[1]['valid'])

    def test_text_runner_requires_explicit_absence_of_encoder(self):
        from unittest.mock import patch
        from fault_injection.b3.service_visual_cache import worker,verify_worker
        runner=NS(encoder_cache=None,reset_encoder_cache=lambda:None,
                  supports_mm_inputs=False,is_first_pp_rank=True,
                  model_config=NS(supports_multimodal_inputs=False))
        with patch('fault_injection.b3.service_admission.runner_api',return_value='v2'):
            row=worker(runner,'declared')
            self.assertTrue(row['text_only'])
            verify_worker(row,'v2',empty=True)
            import sys
            stub=NS(NO_OP_EC_CONNECTOR=object())
            with patch.dict(sys.modules,{'vllm.v1.worker.gpu.ec_connector':stub}),patch.object(
                    runner,'ec_connector',stub.NO_OP_EC_CONNECTOR,create=True):
                self.assertEqual(row,worker(runner,'declared'))
            for key,value in [('supports_mm_inputs',True),('is_first_pp_rank',False),
                              ('model_config',NS()),('ec_connector',object())]:
                with patch.object(runner,key,value,create=True),self.assertRaisesRegex(
                        ValueError,'TEXT_ENCODER'):
                    worker(runner,'declared')

    def test_fusion_helper_needs_a_proven_fallback(self):
        from unittest.mock import patch
        import sys
        from fault_injection.b3.bindings.linear import visible_activation
        def helper(act_fn,x,linear):
            return act_fn(x)
        def forward(self,x):
            return maybe_fused_act_quant(self.act_fn,x,self.down_proj)
        m=object()
        mod=NS(maybe_fused_act_quant=helper,get_input_quant_key=lambda down:'int8',
               _FUSED_ACT_QUANT={})
        with patch.dict(forward.__globals__,maybe_fused_act_quant=helper),patch.dict(
                sys.modules,{'vllm.model_executor.layers.fusion.fused_act_quant':mod}):
            self.assertTrue(visible_activation(forward,m,None))
            mod._FUSED_ACT_QUANT[(type(m),'int8')]=object()
            self.assertFalse(visible_activation(forward,m,None))

    def test_single_and_fused_weighted_norm(self):
        x=torch.randn(3,8).bfloat16()
        w=torch.nn.Parameter(torch.linspace(.6,1.4,8).bfloat16(),requires_grad=False)
        m=NS(weight=w,variance_epsilon=1e-6)
        self.assertFalse(parameters(NS(weight=torch.nn.Parameter(w),variance_epsilon=1e-6),8)[0].requires_grad)
        for add in (None,torch.ones_like(x)):
            value=x if add is None else x+add
            y=(value.float()*torch.rsqrt(value.float().square().mean(-1,True)+1e-6)*w.float()).bfloat16()
            for mode in ('norm_output','variance_over','variance_under'):
                from fault_injection.b3.service_catalogue import CONTRACTS,NORM
                spec=next(c for c in CONTRACTS.values() if c.role==NORM and
                          c.mode==mode)
                result,private,changed=normalized(x,y if add is None else (y,value),add,m,[Span('a',0,2)],spec)
                self.assertTrue(changed)
                self.assertTrue(torch.equal(private[2],y[2]))
                if add is not None:self.assertIs(result[1],value)
        with self.assertRaisesRegex(ValueError,'RMS_PARAMETERS'):
            parameters(NS(weight=None,variance_epsilon=1e-6),8)

    def test_direct_head_and_gated_head_must_not_be_confused(self):
        local=torch.tensor([[float('inf'),0.]])
        raw=local.repeat(1,2)
        self.assertEqual(check_softcap(local,raw,raw,[0],2,None)['final_inf'],2)
        with self.assertRaisesRegex(ValueError,'LOGIT_DIRECT_INF'):
            check_softcap(local,raw,raw.clamp_max(20),[0],2,None)

    def test_direct_read_needs_exact_operand(self):
        class Binding(Paged):
            module=NS(branch='direct_attention_denominator',tp=(0,))
            active=lambda self:True
            first_failure=None
            def record(self,p,c,**fields): self.report=fields
            def _reject(self,reason,*args): self.first_failure=reason
        s=Binding()
        p=torch.randn(1,12)
        for x in (p,p+1):
            s.reader=dict(path='edge',private=p,changed=True,diag={},
                          ticket=dict(rank=0,identity=(),state='ready',replicas=[0]))
            self.assertIs(s.gated_read('edge',lambda a:a,x),x)
        self.assertEqual(s.report['direct'],1)
        self.assertEqual(s.first_failure,'PAGED_DIRECT_READER')

    def test_family_does_not_authorize_operators(self):
        for n in ('Ascend950','Ascend 950PR','950DT','Ascend910_9501','910_95'):
            v=classify_soc(n)
            self.assertEqual(v['family'],'A5')
            self.assertEqual(v['provider_compatibility'],'UNVERIFIED')
        for n in ('Ascend910_9401','name says A5','910_'):
            self.assertIsNone(classify_soc(n)['family'])
        self.assertEqual(classify_soc('Ascend910B4')['family'],'A2')
        self.assertEqual(classify_soc('Ascend910_9391')['family'],'A3')
