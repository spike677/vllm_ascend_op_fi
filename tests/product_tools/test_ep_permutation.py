"""Bounded CPU controls for the new diagnostic. No service is started."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase

import torch

from dcatpfi_tools.service_ep_observer import (fingerprint, floating, observed_dispatch,
                                               observed_combine)
from ep_observation_review import pair, one
from ep_permutation import trace
from test_ep_observation_review import record


def sample(*, invalid=2, reverse=True):
    gathered=torch.arange(4*256,dtype=torch.float32).reshape(4,256)
    w=torch.ones(4,8)
    w[invalid,0]=float('nan')
    owners=[list(range(128)),list(range(128,256))]
    rows=[record(i) for i in range(2)]
    for i,r in enumerate(rows):
        r['sequence_parallel']=False
        events=r['events']
        ids=one(events,'fused_experts')['ids']
        logical=torch.tensor(ids,dtype=torch.int32)
        physical=logical.to(torch.int64)
        shard=gathered.chunk(2)[i]
        events[1].update(source=floating(shard),gathered=floating(gathered),
                         parts=[fingerprint(t) for t in gathered.chunk(2)])
        one(events,'_select_experts').update(scores=floating(gathered),selected=ids,
            logical=fingerprint(logical),weights=floating(w))
        # Physical destination order need not agree with token order.
        addr=torch.zeros_like(physical,dtype=torch.int32)
        for j in range(4):
            for k in range(4):
                slot=3-j if reverse else j
                addr[j,4*i+k]=-(4*k+slot)
        local=w*((physical//128)==i)
        md=NS(expanded_row_idx=addr.flatten(),topk_weights=local)
        inputs=NS(topk_weights=w,topk_ids=physical,routing=NS(apply_router_weight_on_input=False))
        observed_dispatch(one(events,'token_dispatch'),inputs,NS(combine_metadata=md))
        observed_combine(one(events,'npu_moe_token_unpermute'),local.bfloat16(),addr.flatten())
    step=pair(rows,[1,0],{1:owners[0],0:owners[1]},1)
    return rows,step,owners


class Permutation(TestCase):
    def test_nan_in_one_dummy_is_not_finite_remote_work(self):
        left=trace(*sample())
        right=trace(*sample(reverse=False))
        diag=left['nonfinite_and_nonlocal']
        self.assertEqual(diag['dummy_nonlocal_nonfinite'],1)
        self.assertEqual(diag['dummy_reader_nan'],2)
        self.assertEqual(diag['valid_reader_nonfinite'],0)
        self.assertEqual(left['cpu_reference'][0]['stats']['first_omitted'],(0,0))
        self.assertEqual(right['cpu_reference'][0]['stats']['first_omitted'],(1,0))
        self.assertNotEqual(left['cpu_reference'][0]['order_sha256'],
                            right['cpu_reference'][0]['order_sha256'])

    def test_nonfinite_business_fails(self):
        rows,step,owners=sample()
        for r in rows:
            g=r['events'][1]['gathered']
            g['nan'][0]=1
            one(r['events'],'_select_experts')['scores']=deepcopy(g)
        with self.assertRaisesRegex(ValueError,'EP_NONFINITE_BUSINESS'):
            trace(rows,step,owners)

    def test_reader_cross_checks(self):
        for reason in ('EP_SOURCE_CHANGE','EP_SCORE_READER','EP_PROBS_CHANGE','EP_INDEX_CONTENT',
                       'EP_FINITE_COUNTS','EP_SELECTION_TO_DISPATCH','EP_SP','MOE_DISPATCH_ORDER'):
            rows,step,owners=sample()
            events=rows[1]['events']
            unperm=one(events,'npu_moe_token_unpermute')
            if reason=='EP_SOURCE_CHANGE':
                events[1]['parts'].reverse()
            elif reason=='EP_SCORE_READER':
                one(events,'_select_experts')['scores']['sha256']='other'
            elif reason=='EP_PROBS_CHANGE':
                unperm['weights']['sha256']='changed'
            elif reason=='EP_INDEX_CONTENT':
                unperm['expanded'][4]=0
            elif reason=='EP_FINITE_COUNTS':
                unperm['finite'][2][0]=True
            elif reason=='EP_SELECTION_TO_DISPATCH':
                old=one(events,'_select_experts')
                old['selected']=deepcopy(old['selected'])
                old['selected'][0][0]=7
            elif reason=='EP_SP':
                rows[1]['sequence_parallel']=True
            else:
                unperm['expanded'][4]=0
                digest=fingerprint(torch.tensor(unperm['expanded'],dtype=torch.int32).reshape(-1,8))
                one(events,'token_dispatch')['expanded_digest']=unperm['expanded_digest']=digest
            with self.assertRaisesRegex(ValueError,reason):
                trace(rows,step,owners)
