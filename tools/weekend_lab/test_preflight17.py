import unittest
from q4_preflight import weight_block,checked_refusal

class Preflight(unittest.TestCase):
    def test_dtype(self):
        for name in ('b3.row2.weight_bit_corruption','generic.weight.zero'):
            self.assertTrue(weight_block(name,[dict(weight_dtype='torch.bfloat16')]))
            self.assertTrue(weight_block(name,[{}]))
            self.assertIsNone(weight_block(name,[dict(weight_dtype='torch.int8')]))
    def test_safe(self):
        audit=dict(owner=None,recovery_required=False,active_hooks=0,kv_leases=0,method_pins=0,
            snapshots=0,native_regions=0,hccl_state=0,hccl_buffer_bytes=0,pending=0)
        rows=[dict(rank=r,ok=False,audit=dict(rank=r,**audit)) for r in range(2)]
        reply=dict(exit_code=4,state_unchanged=True,scheduler_paused=False,service_healthy=True,ranks=rows)
        self.assertTrue(checked_refusal(reply,4))
        for overrides in [dict(service_healthy=False),dict(state_unchanged=False),dict(scheduler_paused=True),dict(ranks=rows[:1])]:
            self.assertFalse(checked_refusal({**reply,**overrides},4))
        rows[-1]['audit']['snapshots']=1
        self.assertFalse(checked_refusal(reply,4))

class RealQKV(unittest.TestCase):
    def test_selection(self):
        import copy,json
        from q4_preflight import resolve_int8
        from qkv_1214 import build,BASE
        raw=json.loads((BASE/'dcat-blue-1214-q4-survey-r4/census14-end.json').read_bytes())
        k=resolve_int8(raw)
        self.assertTrue(k.endswith('layers.3.self_attn.qkv_proj'))
        with self.assertRaises(ValueError):resolve_int8(raw[:1])
        for r in raw:
            r['modules']={k:r['modules'][k]}
        for attr,v in [('dtype','bfloat16'),('format',2),('aliases',2),('storage',100),('offset',1)]:
            pair=copy.deepcopy(raw)
            pair[1]['params'][k+'.weight'][attr]=v
            with self.assertRaises(ValueError):resolve_int8(pair)
        _,files,pin=build('q4','qkv-r1')
        for n,s in files.items():
            if n.endswith('.py'):compile(s,n,'exec')
        self.assertEqual(json.loads(files['qkv-site.json'])['site'],k)

    def test_original_rejection(self):
        from q4_preflight import checked_refusal,weight_block
        from qkv_1214 import BASE
        import json,hashlib
        p=BASE/'dcat-blue-1214-q4-qproduct-r2'
        hashes=json.loads((p/'SHA256SUMS.json').read_bytes())
        def original(tag):
            f='b3.row2.weight_bit_corruption-inject'+tag+'.json'
            data=(p/f).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(),hashes[f])
            return json.loads(data)
        denied=original('')
        self.assertIsNone(denied.get('recovery_proven'))
        self.assertTrue(checked_refusal(denied,original('-process')['rc']))
        self.assertEqual(weight_block('b3.row21.weight_scale_corruption',[dict(weight_dtype='torch.bfloat16')]),'B3_WEIGHT_LAYOUT')
        self.assertFalse(checked_refusal({**denied,'state_unchanged':False},4))
