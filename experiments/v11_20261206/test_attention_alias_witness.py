import unittest
import torch
from fault_injection.b3.attention_alias_witness import PrivateWriteWitness


def case():
    # Include distinct NaN payload and negative zero; floating equality is invalid.
    base=torch.tensor([0x7fc1,-32768,0x3f80,0x4000],dtype=torch.int16).view(torch.bfloat16).reshape(2,2)
    view=base.view(2,1,2);ctx=dict(site='layer',allocations=[base])
    witness=PrivateWriteWitness(ctx,view,'layer')
    saved=base.clone();private=view.clone();private.fill_(7)
    ctx.update(base=base,saved=saved,private=private)
    return witness,ctx,private


class AliasWitnessTests(unittest.TestCase):
    def test_nan_payload_zero_sign_and_saved_original_are_exact(self):
        w,ctx,result=case();proof=w.finish(ctx,result,real_writer_calls=1)
        self.assertEqual(proof['base_before'],proof['base_after'])
        self.assertNotEqual(proof['completed_writer'],proof['base_after'])
        self.assertFalse(proof['downstream_consumer_proven'])
        with self.assertRaises(ValueError):w.finish(ctx,result,real_writer_calls=1)

    def test_changed_base_replayed_writer_foreign_context_or_return_refuse(self):
        for kind in ('nan','zero','replay','context','return'):
            w,ctx,result=case();calls=1
            if kind=='nan':ctx['base'].view(torch.int16)[0,0]=0x7fc2
            if kind=='zero':ctx['base'].view(torch.int16)[0,1]=0
            if kind=='replay':calls=2
            if kind=='context':ctx=dict(ctx)
            if kind=='return':result=result.clone()
            with self.assertRaises(ValueError):w.finish(ctx,result,real_writer_calls=calls)


if __name__=='__main__':unittest.main()
