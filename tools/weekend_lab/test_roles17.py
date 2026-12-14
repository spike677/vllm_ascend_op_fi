import hashlib,json,unittest,torch
from test_more14 import extract
from qkv_1214 import build

class Roles(unittest.TestCase):
    def test_boundaries(self):
        env=dict(torch=torch)
        extract('qroles17.py','def shifted','def install',env)
        for positions in (torch.arange(4100),torch.arange(4100).expand(3,-1)):
            t=positions[...,None].float()
            low=env['shifted'](t,positions,6)
            prev=env['shifted'](t,positions,22)
            self.assertTrue(torch.equal(low[...,4095,:],t[...,4095,:]))
            self.assertTrue(torch.equal(low[...,4096:4098,:],t[...,:2,:]))
            self.assertTrue(torch.equal(prev[...,4096,:],t[...,4095,:]))
            self.assertTrue(torch.equal(t[...,0],positions))
            with self.assertRaises(AssertionError):env['shifted'](t,positions+1,6)
    def test_role_plan(self):
        name,files,pin=build('q4','qroles-test')
        self.assertTrue(json.loads(files['request.json'])['return_token_ids'])
        self.assertEqual(json.loads(files['qkv-site.json'])['rows'],[3,12,18,19,22,30,14,40,41,39,6])
        for k,b in files.items():
            if k.endswith('.py'):compile(b,k,'exec')

    def test_duplicate_registration(self):
        env={}
        extract('qkv17.py','def unique_parameter','def install',env)
        m=torch.nn.Linear(3,4)
        check=env['unique_parameter']
        self.assertEqual(check(m,m.weight),'weight')
        with self.assertRaises(ValueError):check(m,m.weight.clone())
        m.shared=m.weight
        with self.assertRaises(ValueError):check(m,m.weight)
        m.shared=torch.nn.Parameter(m.weight.detach()[1:])
        with self.assertRaises(ValueError):check(m,m.weight)

    def test_cache_consumer_and_restoration(self):
        from unittest.mock import patch
        from types import SimpleNamespace as NS
        from pathlib import Path
        from qkv_1214 import ROOT
        import sys,inspect
        env=dict(torch=torch,hashlib=hashlib,inspect=inspect,Path=Path)
        extract('routing_probe.py','def digest','def install',env)
        def check(v,why):
            if not v:raise ValueError(why)
        env.update(check=check,SITE='attn',SOURCE=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        path=ROOT/'.codex-tmp/contracts-candidates/p3-core-idle-n-20261212/source/fault_injection/b3/q4_qsa.py'
        exec('def seq('+path.read_text().split('def seq(',1)[1].split('class QSA:',1)[0],env)
        extract('qcache17.py','def destination','###',env)
        for bad in ([0,1,2],[128,129,129],[254,255,256],[128,129,135]):
            with self.assertRaises(ValueError):env['destination'](torch.tensor(bad),3,40)
        n=7
        class Impl:
            def do_kv_cache_update(self,layer,k,v,cache,mapping):
                for t,x in zip(cache,(k,v)):
                    for i,s in enumerate(mapping.tolist()):env['view'](t,s).copy_(x[i])
            def _dispatch_qsa(self,layer,q,cache,meta,out,*args):
                return torch.cat([a[1,:n] for a in cache],dim=-1)
        mapping=torch.arange(128,128+n)
        main=NS(num_actual_tokens=n,block_table=torch.tensor([[1]]),slot_mapping=mapping)
        side=NS(num_actual_tokens=n,token_to_req=torch.zeros(n),logical_positions=torch.arange(n))
        modules={'vllm_ascend.models.qwen4_exp.qsa':NS(AscendQSAImpl=Impl),
                 'vllm_ascend.models.qwen4_exp.capabilities':NS(use_qsa_hotpath=lambda:False),
                 'vllm.forward_context':NS(get_forward_context=lambda:NS(attn_metadata={'K':side,'attn.attn':main}))}
        for mode in (14,40,41):
            for trial in ('observe','inject','wrong_request'):
                m=NS(impl=Impl(),layer_name='attn.attn',indexer=NS(skip_topk=False,compress_ratio=4,token_topk=2048,raw_key_cache=NS(prefix='K')),
                     topk_indices_buffer=torch.zeros((n,515),dtype=torch.long))
                m.topk_indices_buffer[-1,512:]=torch.tensor([4,5,6])
                side.token_to_req[-1]=int(trial=='wrong_request')
                ev=dict(site='attn',calls=0,reads=0,writes=0,changed=0,steps=[])
                pins=env['Pins']()
                with patch.dict(sys.modules,modules):env['install'](m,ev,pins,mode,trial!='observe')
                k=torch.linspace(0.12,1.5,n*256).view(n,1,256).bfloat16()
                v=k.clone()
                cache=[torch.zeros((2,128,1,256),dtype=k.dtype) for _ in (1,2)]
                m.impl.do_kv_cache_update(m,k,v,cache,mapping)
                result=m.impl._dispatch_qsa(m,None,cache,main,None,side.token_to_req,side.logical_positions,None)
                pins.remove()
                self.assertEqual('rejected' in ev,trial=='wrong_request')
                self.assertEqual(ev['writes'],int(trial=='inject'))
                self.assertEqual(ev['reads'],int(trial!='wrong_request'))
                self.assertEqual(torch.equal(result,torch.cat([k,v],-1)),trial!='inject')
                self.assertTrue(all(torch.equal(t[1,:n],k) for t in cache))
                self.assertFalse(ev.get('pending'))

    def test_restricted_k_is_not_output_scaling(self):
        env=dict(torch=torch)
        extract('qroles17.py','def limited_head','def role',env)
        x=torch.ones(1,2048,dtype=torch.bfloat16)
        w=torch.zeros(2,2048,dtype=x.dtype)
        w[0,:32]=1
        w[1,32:64]=1
        self.assertEqual((x@w.T).tolist(),[[32.,32.]])
        self.assertEqual(env['limited_head'](x,w).tolist(),[[32.,0.]])
