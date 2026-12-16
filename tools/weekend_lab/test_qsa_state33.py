"""Independent buffer and consumer checks. The loop below substitutes only the device store."""
import unittest
from types import SimpleNamespace

import torch

from fault_injection.b3.service_qsa_state import MainWrite
from fault_injection.b3.service_alias import Owner
from fault_injection.b3.service_qsa_pages import Row


class Writes(unittest.TestCase):
    def setUp(self):
        self.caches=tuple(torch.full((4,128,1,16),-53,dtype=torch.bfloat16) for _ in range(2))
        self.ref=[v.clone() for v in self.caches]
        self.items={}
        self.spec=SimpleNamespace(mode='misdirect_k',gain=1)

    def step(self,n,*,names=('A','B'),reset=(),phase=(),visible=None,flat=False,stop=False):
        active=[]
        for i,name in enumerate(names):
            a=ord(name)-65
            active.append(Row(i,i,Owner(name,a+4,128*(a+1)+n,n),name in phase))
        slots=torch.tensor([r.slot() for r in active]+[-1])
        k=torch.arange(16,dtype=torch.bfloat16).repeat(len(active)+1,1,1)
        for i,r in enumerate(active):
            k[i]+=3*(n+1)+r.owner.request_slot
        v=k.neg()
        orig=(k.clone(),v.clone(),slots.clone())
        a=MainWrite(self.spec,self.caches,active,k.flatten(1) if flat else k,
                    v.flatten(1) if flat else v,slots,self.items,set(reset))
        a.seed()
        for i,r in enumerate(active):
            for cache,payload in zip(self.caches,(a.key,a.value)):
                page,slot=divmod(int(a.mapping[i]),128)
                cache[page,slot].copy_(payload[i].reshape(1,16))
            self.ref[0][r.page(),n].copy_(k[i])
            self.ref[1][r.page(),n].copy_(v[i])
        self.assertTrue(all(torch.equal(u,b) for u,b in zip((k,v,slots),orig)))
        self.assertTrue(torch.equal(self.caches[1],self.ref[1]))
        self.assertEqual(a.mapping[-1].item(),-1)
        if not stop:
            group=a.decoded
            a.before_read(group)
            a.consumed(group,[set(range(n+1)) if visible is None else visible for _ in group],sample=True)
        self.items=a.writes
        return a

    def test_redirect_after_real_decode_then_read(self):
        self.step(15)
        a=self.step(16,names=('B','A'),flat=True)
        self.assertEqual(a.mapping.tolist(),[271,143,-1])
        self.assertEqual(a.counters['read_misdirected'],0)
        b=self.step(17)
        self.assertEqual(b.counters['read_misdirected'],2)
        for sample in b.examples:
            dst=sample['destination']
            self.assertEqual(sample['source'],dst['key'])
            self.assertEqual(sample['key'],dst['source'])
            self.assertNotEqual(sample['source'],sample['key'])
            self.assertEqual(dst['slot']+1,sample['slot'])
        for j in (1,2):
            # Only K changes. V is checked for the full pool at every step.
            a,c=self.caches[0][j],self.ref[0][j]
            self.assertTrue(torch.equal(a[15],c[16]) and torch.equal(a[16],c[15]))
            self.assertTrue(torch.equal(a[:15],c[:15]) and torch.equal(a[17:],c[17:]))
        self.assertEqual(b.mapping.tolist(),[145,273,-1])

    def test_recycled_or_cancelled(self):
        self.step(4)
        a=self.step(5,names=('A',),reset=('A',))
        self.assertEqual(a.counters['changed'],0)
        b=self.step(6,names=('B',))
        self.assertEqual(b.counters['changed'],0)

    def test_overwritten_destination_rejected(self):
        self.step(1)
        self.step(2)
        self.caches[0][1,1].zero_()
        with self.assertRaisesRegex(ValueError,'STORED_ROW_CHANGED'):
            self.step(3)

    def test_fully_mapped_but_not_selected(self):
        self.step(1)
        self.step(2)
        b=self.step(3,visible={2,3})
        self.assertFalse(b.examples)
        self.assertEqual(b.counters['read_misdirected'],0)

    def test_never_target_completed_page(self):
        self.step(126)
        self.assertEqual(self.step(127).counters['changed'],0)

    def test_quantized_key_with_prefill_and_padding(self):
        self.spec=SimpleNamespace(mode='key_post_int4',gain=16)
        self.step(7,phase=('B',))
        a=self.step(8,phase=('B',),flat=True)
        self.assertTrue(torch.equal(self.caches[0][2],self.ref[0][2]))
        self.assertEqual(a.counters['read_quantized'],1)
        self.assertNotEqual(a.examples[0]['key'],a.examples[0]['source'])
        ref=self.ref[0][1,8].float()
        delta=ref.abs().max()/7/16
        expected=torch.minimum(torch.floor(ref/delta+0.5),torch.tensor(7.))*delta
        self.assertTrue(torch.equal(expected.bfloat16(),self.caches[0][1,8]))

    def test_repeated_read_rejected(self):
        x=self.step(4)
        with self.assertRaisesRegex(ValueError,'GBSA_ORDER'):
            x.before_read(x.decoded)

    def test_pre_read_value_drift(self):
        x=self.step(5,stop=True)
        self.caches[1][2,5].add_(1)
        with self.assertRaisesRegex(ValueError,'STORED_ROW_CHANGED'):
            x.before_read(x.decoded)
