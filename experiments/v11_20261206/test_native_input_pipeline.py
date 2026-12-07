import copy
import inspect
import types
import unittest
from unittest.mock import patch
import torch
from test_native_lease_observer import native,Event
from test_native_input_observer import Norm
from fault_injection.b3.quant import QuantMode
from fault_injection.b3.quant_contracts import QuantContracts
from fault_injection.b3 import quant_contract_join as joins,quant_contract_observer as capture,native_input_join as native_join
from fault_injection.b3.native_input_observer import NativeInputObserver,InputCalls
from fault_injection.b3.environment import fingerprint

LIB=torch.library.Library('native20_contract_cpu','DEF')
LIB.define(joins.DQ.replace('npu::',''))
LIB.define(joins.QMM.replace('npu::',''))
LIB.impl('npu_dynamic_quant',lambda x,**kw:(x.round().clamp(-128,127).to(torch.int8),torch.ones(x.shape[0],dtype=torch.float32)),'CPU')
LIB.impl('npu_quant_matmul',lambda x,w,s,**kw:(x.float()@w.float()).to(torch.bfloat16),'CPU')
DQ=torch.ops.native20_contract_cpu.npu_dynamic_quant.default
QMM=torch.ops.native20_contract_cpu.npu_quant_matmul.default

class Scheme:
    def apply(self,layer,x,bias=None,tp_rank=0):
        q,s=DQ(x,dst_type=1)
        return QMM(q,layer.weight,layer.weight_scale,pertoken_scale=s,output_dtype=15,bias=bias)

class NativeInputPipelineTests(unittest.TestCase):
    def report(self,fault):
        source=torch.arange(1,17).reshape(2,8).to(torch.bfloat16);x=torch.ones_like(source)
        module=types.SimpleNamespace(weight=torch.ones(8,3,dtype=torch.int8),weight_scale=torch.ones(3,dtype=torch.bfloat16));site='layer.q'
        r=types.SimpleNamespace(native=native() if fault else None,native_config={},owner='owner' if fault else None,
            generation=1,in_step=True,sequence=1,request_ids=['p'],boot_id='boot',indices={site:0},
            counts=torch.zeros(1,3,dtype=torch.int64),failure=None,recipe={'handler':'input_buffer_swap'},native_residuals={'layer':source},pending={})
        scheme=Scheme();original=scheme.apply
        def owned(layer,x,*args,_site=site,_module=module,**kwargs):
            if r.owner is None:return original(layer,x,*args,**kwargs)
            with QuantMode(r,_site,x):return original(layer,x,*args,**kwargs)
        scheme.apply=owned
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
        o=NativeInputObserver(torch.nn.Module(),runner,rank=0)
        calls=InputCalls(o,r,[(site,module,owned)],baseline=not fault);o.native_calls=calls
        norm=Norm();calls.install_norms({'layer':types.SimpleNamespace(input_layernorm=norm,post_attention_layernorm=Norm())})
        QuantContracts._observe_apply(o,site,module,scheme,owned,inspect.signature(Scheme.apply))
        with patch.object(torch,'npu',types.SimpleNamespace(Event=Event),create=True),patch('fault_injection.b3.native.factory',side_effect=lambda *a:native()), \
             patch.object(joins,'DQ',str(DQ._schema)),patch.object(joins,'QMM',str(QMM._schema)), \
             patch.object(capture,'OBSERVED_SCHEMAS',(str(DQ._schema),str(QMM._schema))),patch.object(native_join,'DQ',str(DQ._schema)):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':2}),),{}):
                norm(x,source);y=scheme.apply(module,x);result=y@torch.ones(3,2,dtype=torch.bfloat16)
            o.remove();self.assertEqual(o.errors,[])
            report=dict(complete=True,errors=[],phase='fault' if fault else 'baseline',rank=0,members=[0,1],
                roles={'decoder.native_residual_projection':[site]},tp_group=dict(members=[0,1],local_rank=0,name='tp'),
                recipe_name='b3.row20.input_buffer_swap' if fault else None,handler='input_buffer_swap' if fault else None,
                active_sites=[site] if fault else [],counter_delta={site:r.counts[0].tolist()} if fault else None,
                pages=[o.page(i,256) for i in range(0,len(o.events),256)])
            report['sha256']=fingerprint(report)
            proof=native_join.review(report)
            # Keep all envelope hashes valid while corrupting the actual pair.
            bad=copy.deepcopy(report)
            for page in bad['pages']:
                for e in page['events']:
                    if e.get('schema')==str(QMM._schema):e['inputs']['pertoken_scale'][0]['storage_id']='foreign'
                page['sha256']=fingerprint({k:v for k,v in page.items() if k!='sha256'})
            bad['sha256']=fingerprint({k:v for k,v in bad.items() if k!='sha256'})
            with self.assertRaisesRegex(ValueError,'SCALE_JOIN'):native_join.review(bad)
        return proof,result

    def test_whole_actual_pipeline_baseline_and_fault(self):
        baseline,b=self.report(False);fault,f=self.report(True)
        self.assertFalse(torch.equal(b,f));self.assertEqual(len(baseline['proofs']),1)
        self.assertEqual(fault['proofs'][0]['native']['bytes'],32)

if __name__=='__main__':unittest.main()
