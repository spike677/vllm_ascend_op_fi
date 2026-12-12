import os
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock,patch
import torch
from fault_injection.b3.recipes import RECIPES
from fault_injection.b3.q4_state import TRIALS
from fault_injection.b3.q4_qsa import TRIALS as qsa
from fault_injection.b3.q4_router import TRIALS as router, Router
from dcatpfi_tools.b3_control import complete_catalogue


class TestRouter(TestCase):
    def test_complete(self):
        names=set(RECIPES)|set(TRIALS)|set(qsa)|set(router)
        self.assertFalse(complete_catalogue([names,names]))
        with patch.dict(os.environ,DCAT_QWEN4_STATE_TRIAL='single-request-v1',DCAT_B3_AUTHORITY='dedicated-candidate'):
            self.assertTrue(complete_catalogue([names,names]))
            fewer=names-{'q4.gdn.conv_zero'}
            self.assertFalse(complete_catalogue([names,fewer]))
            self.assertFalse(complete_catalogue([fewer,fewer]))
            wrong=fewer|{'unreviewed'}
            self.assertFalse(complete_catalogue([wrong,wrong]))
            with patch.dict(os.environ,DCAT_B3_AUTHORITY='none'):
                self.assertFalse(complete_catalogue([names,names]))

    def test_router_join(self):
        for changed in (False,True):
            r=NS(owner='x',generation=1,state_scheduled={'r':5},request_ids=['r'],sequence=3,
                 counts=torch.zeros(1,3,dtype=torch.long),in_step=True,effect_changes=Mock(),
                 state_events=[],failure=None,daily_suspended=False)
            obj=NS(routed_experts=object())
            c=Router(r,obj)
            x=torch.arange(1280,dtype=torch.float32).reshape(5,256)
            z=c.invoke(lambda:x,'_apply_router_linear')
            self.assertFalse(torch.equal(x,z))
            weights,ids=torch.topk(z,8)
            c.invoke(lambda **k:(weights,ids),'_select_experts',router_logits=z)
            mock=Mock(return_value=NS(routed_out=torch.ones((5,2048))))
            c.invoke(mock,'apply',layer=obj.routed_experts,topk_ids=ids.clone() if changed else ids,
                     x=z,topk_weights=weights)
            mock.assert_called_once()
            self.assertEqual(r.counts.tolist(),[[1,int(not changed),int(changed)]])
            self.assertEqual(len(r.state_events),int(not changed))
