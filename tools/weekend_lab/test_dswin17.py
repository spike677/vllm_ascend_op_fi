import sys,torch,unittest,json
from types import SimpleNamespace as NS
from unittest.mock import patch
from test_more14 import extract,D
from dswin_1214 import build

def fixture():
    import hashlib
    env=dict(torch=torch,hashlib=hashlib)
    extract('routing_probe.py','def digest','def router_noise',env)
    extract('routing_probe.py','class Pins','def install',env)
    extract('ds_cache17.py','def coordinates','def input20',env)
    return env

class Page(unittest.TestCase):
    def test_build(self):
        name,f=build('v41','dswin-r1')
        self.assertIn(b'ds_cache17',f['routing_probe.py'])
        self.assertEqual(json.loads(f['config.json'])['text_config']['compress_ratios'],[0,2,1,1])
        self.assertIn(b'for mode in (20, 14, 40, 41, 37)',f['run_window.py'])
    def test_page(self):
        c=fixture()['coordinates']
        slots=[[1,i] for i in range(64)]
        self.assertEqual(c(slots,64,128),1)
        for s in [slots[1:],slots[::-1],slots[:-1]+[[0,63]],slots[:-1]+[[1,62]]]:
            with self.assertRaises(AssertionError):c(s,64,128)
    def test_consumer(self):
        env=fixture()
        from pathlib import Path
        source=D/'ds_cache17.py'
        env.update(Path=Path,SOURCE=env['hashlib'].sha256(source.read_bytes()).hexdigest())
        extract('ds_cache17.py','def install','\n# END',env)
        coords=torch.tensor([[1,i] for i in range(64)])
        x=torch.randn(64,512,dtype=torch.bfloat16)
        cache=torch.zeros(3,128,1,512,dtype=torch.bfloat16)
        attn=NS(dsa_attn=NS(swa_cache_layer=NS(kv_cache=[cache])))
        model=NS(named_modules=lambda:[('model.layers.0.self_attn',attn)],get_submodule=lambda n:attn)
        def scatter(cache,indices,values):cache[1,:64,0]=values
        ds=NS(scatter_cache_sk=scatter,__file__=str(source))
        def consume(q,**kw):return kw['ori_kv'][1,:64,0].clone(),None
        ops=NS(npu_sparse_flash_mla=consume)
        with patch.dict(sys.modules,{'vllm_ascend.attention':NS(dsa_v41=ds)}),patch.object(torch.ops,'_C_ascend',ops):
            for mode in (14,40,41):
                for live in (False,True):
                    ev=dict(reads=0,calls=0,writes=0,consumers=[])
                    pins=env['Pins']()
                    def forward():
                        ds.scatter_cache_sk(cache,coords,x)
                        return ops.npu_sparse_flash_mla(x,ori_kv=cache,cmp_ratio=0,layout_kv='PA_BBND',
                            cu_seqlens_q=torch.tensor([0,64]),seqused_ori_kv=torch.tensor([64]),ori_block_table=torch.tensor([[1]]))
                    attn.forward=forward
                    env['install'](ev,pins,model,NS(compress_ratios=[0]),mode,live)
                    ds.scatter_cache_sk(cache,coords,x)
                    self.assertEqual(ev['scatter_calls'],0)
                    out,_=attn.forward()
                    pins.remove()
                    self.assertTrue(torch.equal(cache[1,:64,0],x))
                    self.assertTrue(torch.equal(out,env['modify'](x,mode) if live else x))
                    self.assertEqual((ev['reads'],ev['writes']),(1,int(live)))
                    self.assertIs(ops.npu_sparse_flash_mla,consume)
                    self.assertIs(ds.scatter_cache_sk,scatter)
    def test_variants(self):
        modify=fixture()['modify']
        x=torch.randn(64,512,dtype=torch.bfloat16)
        y=modify(x,14)
        self.assertTrue(torch.equal(x[:,:448],y[:,:448]))
        self.assertFalse(torch.equal(x,y))
        self.assertTrue(torch.equal(modify(x,40)[-2:],x[-2:].flip(0)))
        self.assertEqual(modify(x,41)[:,-1].count_nonzero().item(),0)
        with self.assertRaises(AssertionError):modify(x*float('nan'),14)
