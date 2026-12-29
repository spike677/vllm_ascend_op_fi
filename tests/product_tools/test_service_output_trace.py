import unittest
import numpy as np

from tools.service_validation.output_trace import locations, audit


class OutputTrace(unittest.TestCase):
    def test_reject_sign_nan_and_non_target(self):
        raw=np.zeros((2,248320),dtype='<u2')
        raw[1,[0,124160]]=0x7f80
        self.assertEqual(locations(raw.tobytes(),raw.shape),[1])
        for col,bits in ((0,0xff80),(124160,0x7fc0),(123,0x7f80),(0,0)):
            with self.subTest(col=col,bits=bits),self.assertRaises(ValueError):
                data=raw.copy()
                data[1,col]=bits
                locations(data.tobytes(),data.shape)

    def test_wave_and_off_bounds(self):
        indices={'0':[{}]*6,'1':[{}]*6}
        mask={f'device/logits-rank-{r}/{n:05d}.bin':([0] if 1<n<6 else [])
              for r in indices for n in range(1,7)}
        def read(k):
            if k.startswith('query-') or k=='idle':
                n=6 if k=='idle' else int(k[-1])+2
                return dict(ranks=[dict(rank=i,value=dict(
                    trace=dict(dropped=0,failed=None,calls=n),
                    report=dict(steps=n-1,nonfinite=dict(global_column=i*124160,
                                joined=n-1,received_rows=n-1,changed=n-1),
                                attempts=dict(failed=0)))) for i in range(2)])
            return dict(tokens=[[19]],audit=True,recovery_proven=True)
        self.assertEqual(audit(indices,mask,read)['positive_per_rank'],8)
        for step in (1,2,6):
            wrong=mask.copy()
            for r in indices:
                wrong[f'device/logits-rank-{r}/{step:05d}.bin']=[] if step==2 else [0]
            with self.assertRaises(ValueError):
                audit(indices,wrong,read)
        mask['device/logits-rank-1/00003.bin']=[1]
        with self.assertRaisesRegex(ValueError,'REPLICAS'):
            audit(indices,mask,read)
