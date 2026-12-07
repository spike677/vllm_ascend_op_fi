import types
import unittest
from unittest.mock import patch
import torch
from test_native_lease_observer import native,Event
from test_quant import dynamic_quant,qmm
from fault_injection.b3.quant import QuantMode
from fault_injection.b3.native_input_observer import NativeInputObserver,InputCalls
from fault_injection.b3.native_input_fragment import reviewed_native_copy


class Norm(torch.nn.Module):
    def forward(self,x,residual):return x,residual


class NativeInputObserverTests(unittest.TestCase):
    def exercise(self,fault):
        source=torch.arange(1,17).reshape(2,8).to(torch.bfloat16);x=torch.ones_like(source);before=x.clone()
        module=torch.nn.Module();site='layer.q'
        r=types.SimpleNamespace(native=native() if fault else None,native_config={},owner='owner' if fault else None,
            generation=1,in_step=True,sequence=1,request_ids=['p'],boot_id='boot',indices={site:0},
            counts=torch.zeros(1,3,dtype=torch.int64),failure=None,recipe={'handler':'input_buffer_swap'},
            native_residuals={'layer':source},pending={})
        w=torch.ones(8,3,dtype=torch.int8);scale=torch.ones(3)
        def owned(layer,x,*args,_site=site,_module=module,**kwargs):
            if r.owner is None:
                q,s=dynamic_quant(x);return qmm(q,w,scale,s)
            with QuantMode(r,_site,x):q,s=dynamic_quant(x);return qmm(q,w,scale,s)
        runner=types.SimpleNamespace(input_batch=types.SimpleNamespace(_req_ids=['p'],req_id_to_index={'p':0}))
        o=NativeInputObserver(torch.nn.Module(),runner,rank=0)
        calls=InputCalls(o,r,[(site,module,owned)],baseline=not fault);o.native_calls=calls
        norm=Norm();calls.install_norms({'layer':types.SimpleNamespace(input_layernorm=norm,post_attention_layernorm=Norm())})
        with patch.object(torch,'npu',types.SimpleNamespace(Event=Event),create=True),patch('fault_injection.b3.native.factory',side_effect=lambda *a:native()):
            with o.scope('execute_model',(types.SimpleNamespace(num_scheduled_tokens={'p':2}),),{}):
                norm(x,source);result=owned(module,x)
        o.remove();self.assertTrue(torch.equal(x,before));self.assertEqual(o.errors,[])
        return o,result

    def test_baseline_private_probe_and_actual_fault_consumption(self):
        baseline,original=self.exercise(False);fault,changed=self.exercise(True)
        self.assertFalse(torch.equal(original,changed))
        before=next(e for e in baseline.events if e['kind']=='native20_apply_before')
        self.assertEqual(before['private_probe']['status'],'PRIVATE_NATIVE_ROUNDTRIP_PASSED')
        before=next(e for e in fault.events if e['kind']=='native20_apply_before')
        changed=next(e for e in fault.events if e['kind']=='native20_fault')
        events=[fault.events[i] for i in changed['lease_sequences']]
        proof=reviewed_native_copy(events,before['target'][0],before['proof'],changed['dq_sequence'])
        self.assertEqual(proof['bytes'],32)


if __name__=='__main__':unittest.main()
