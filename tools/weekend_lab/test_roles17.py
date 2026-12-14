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

    def test_router_same_input_with_real_read_boundary(self):
        from types import SimpleNamespace as NS
        import inspect
        from pathlib import Path
        env=dict(torch=torch,hashlib=hashlib,inspect=inspect,Path=Path)
        extract('routing_probe.py','def digest','def install',env)
        extract('qflow17.py','def router','###',env)
        class Expert:
            def _select_experts(self,*,router_logits):
                return torch.topk(router_logits,k=8)
            def apply(self,*,layer,topk_ids,topk_weights):
                return NS(routed_out=topk_ids.float().repeat(1,256))
            def _apply_router_linear(self,x):return x
        m=Expert()
        m.routed_experts=m
        env['methods']=lambda o: [(o,n) for n in ['_apply_router_linear','_select_experts','apply']]
        from tempfile import TemporaryDirectory
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder=Path(temp.name)/'vllm_ascend'
        folder.mkdir()
        env['SOURCES']={}
        for _,key in env['methods'](m):
            (folder/key).write_bytes(key.encode())
            env['SOURCES'][key]=hashlib.sha256(key.encode()).hexdigest()
        env['inspect']=NS(getsourcefile=lambda f:folder/f.__name__)
        env['stamp']=lambda t:dict(shape=list(t.shape),sha=env['digest'](t),ptr=t.data_ptr())
        origin=torch.arange(512).float().view(2,256)
        for live in (False,True):
            pins=env['Pins']()
            e=dict(calls=0,writes=0,reads=0,changed=0,steps=[])
            env['router'](m,e,pins,live)
            data=m._apply_router_linear(origin)
            with self.assertRaises(AssertionError):m._select_experts(router_logits=data.clone())
            w,ids=m._select_experts(router_logits=data)
            with self.assertRaises(AssertionError):m.apply(layer=m,topk_ids=ids.clone(),topk_weights=w)
            m.apply(layer=m,topk_ids=ids,topk_weights=w)
            pins.remove()
            self.assertEqual((e['writes'],e['reads']),(int(live),1))
            if live:
                self.assertEqual(original['input'],e['steps'][0]['input'])
                self.assertNotEqual(original['ids'],e['steps'][0]['ids'])
            else:original=e['steps'][0]

    def test_gdn_slot(self):
        env=dict(torch=torch)
        extract('qstorage17.py','def private_state','def detach',env)
        data=torch.ones(12,4,4096,dtype=torch.bfloat16)
        conv=data[:,:3,:]
        private=env['private_state'](conv,1)
        self.assertTrue(torch.equal(conv[1],private[1]))
        private[1].add_(1)
        self.assertTrue(torch.all(data==1))
        for slot in (0,12):
            with self.assertRaises(AssertionError):env['private_state'](conv,slot)
        with self.assertRaises(AssertionError):env['private_state'](conv.contiguous(),1)

    def test_selected_followup(self):
        from qfollow_1214 import build
        name,files,_=build('q4','qfollow-test',[15,26,6])
        self.assertEqual(json.loads(files['qkv-site.json'])['rows'],[15,26,6])
        self.assertIn(name,json.loads(files['launch.json']))
        for k,b in files.items():
            if k.endswith('.py'):compile(b,k,'exec')
        for wrong in ([],[3,3],[6,15],[44]):
            with self.assertRaises(AssertionError):build('q4','qfollow-test',wrong)

    def test_destination_reaches_consumer_only_with_exact_source(self):
        from types import SimpleNamespace as NS
        class A:
            def forward(self,x):return x
            def combine_and_mix(self,h,x,injection):return h,h[:,:4]+x,injection
        layer=NS(use_hc_sequence_parallel=False,self_attn=A(),mlp_hyper_connection=A())
        env=dict(torch=torch,hashlib=hashlib)
        extract('routing_probe.py','def digest','def install',env)
        extract('qstorage17.py','def bind_destination','###',env)
        for mode in ('plain','inject','misbound'):
            ev=dict(calls=0,reads=0,writes=0,changed=0,steps=[])
            pins=env['Pins']()
            env['bind_destination'](layer,ev,pins,mode!='plain')
            x=layer.self_attn.forward(torch.ones(3,4))
            old=torch.zeros(3,8)
            h,y,_=layer.mlp_hyper_connection.combine_and_mix(old,x if mode!='misbound' else x.clone(),None)
            pins.remove()
            self.assertFalse(old.any())
            self.assertFalse(h[:,4:].any())
            self.assertTrue((y==(2 if mode=='inject' else 1)).all())
            self.assertEqual(ev['writes'],int(mode=='inject'))
            self.assertEqual(ev['reads'],int(mode!='misbound'))

    def test_int8_actual_qmm_inputs(self):
        from types import SimpleNamespace as NS
        from qkv_1214 import ROOT
        from dcatpfi_tools.address_ranges import overlap
        src=ROOT/'.codex-tmp/contracts-candidates/p3-core-idle-n-20261212/source/fault_injection/b3/primitives.py'
        primitives=dict(torch=torch)
        exec('def activation_quant'+src.read_text().split('def activation_quant',1)[1].split('\ndef ',1)[0],primitives)
        api=NS()
        env=dict(hashlib=hashlib,torch=torch,torch_npu=api,activation_quant=primitives['activation_quant'],overlap=overlap)
        extract('routing_probe.py','def digest','def install',env)
        extract('projection_probe.py','def same','class Projection',env)
        extract('qkv17.py','HANDLERS=','class QKV',env)
        src=torch.arange(-4096,4096).float().view(4,2048)/50
        m=NS(weight=torch.ones(2048,5,dtype=torch.int8),weight_scale=torch.ones(5,dtype=torch.bfloat16))
        api.npu_dynamic_quant=lambda x:(x.round().to(torch.int8),torch.ones(4))
        observed=[]
        def matmul(x,w,s,pertoken_scale):
            observed.append((x.clone(),pertoken_scale.clone()))
            return (x.float()@w.float())*s*pertoken_scale[:,None]
        api.npu_quant_matmul=matmul
        for i in (9,11,31,37,20):
            for phase in ('detached','observed','injected'):
                pins=env['Pins']()
                e=dict(calls=0,writes=0,changed=0,steps=[],reads=0)
                env['install'](e,pins,[],m,i,phase!='observed')
                q,ps=api.npu_dynamic_quant(src)
                before=q.clone()
                api.npu_quant_matmul(q.clone() if phase=='detached' else q,m.weight,m.weight_scale,pertoken_scale=ps)
                pins.remove()
                self.assertTrue(torch.equal(q,before))
                self.assertEqual(e['reads'],int(phase!='detached'))
                self.assertEqual(e['writes'],int(phase=='injected'))
                seen,scale=observed[-1]
                self.assertEqual(not torch.equal(seen,before) or not torch.equal(scale,ps),phase=='injected')
                if i==20 and phase=='injected':self.assertTrue(torch.equal(seen[-1],before[-2]))

    def test_long_prompt_single_question(self):
        from qfollow_1214 import build
        _,files,_=build('q4','qfollow-r3',[2,6])
        short=json.loads(files['request.json'])['prompt']
        long=json.loads(files['long-prompt.json'])
        self.assertEqual(short.count('Answer:'),1)
        self.assertEqual(long.count('Answer:'),1)
        self.assertTrue(long.endswith(short))
        self.assertNotIn(b"req['prompt']*2",files['run_window.py'])
        compile(files['run_window.py'],'run_window.py','exec')

    def test_batch_actual_schedule(self):
        from qbatch_1214 import build
        env={}
        extract('qbatch17.py','def schedule','def install',env)
        checked=env['schedule']
        rows=dict(status='OBSERVED',token_row_status='OBSERVED',request_ids=['x','y'],token_row_ranges={'x':[0,5],'y':[5,8]})
        self.assertEqual(checked(rows,{'x':5,'y':3})['count'],8)
        self.assertIsNone(checked(rows,{'x':5,'y':4}))
        self.assertIsNone(checked(rows,{'x':5}))
        self.assertIsNone(checked({**rows,'request_ids':['x']},{'x':5}))
        self.assertIsNone(checked({**rows,'token_row_ranges':{'x':[0,5],'y':[6,9]}},{'x':5,'y':3}))
        _,files,_=build('q4','qbatch-test')
        self.assertEqual(json.loads(files['qkv-site.json'])['rows'],[10])
        self.assertEqual(len(set(json.loads(files['request.json'])['prompt'])),8)
        for k,b in files.items():
            if k.endswith('.py'):compile(b,k,'exec')

    def test_api_order_and_rank_join(self):
        from review_qbatch17 import choices,join
        items=[dict(index=i,token_ids=[1]*4,logprobs=dict(token_logprobs=[0]*4)) for i in reversed(range(8))]
        self.assertEqual(choices({'choices':items})[0]['index'],0)
        items[0]['index']=0
        with self.assertRaises(AssertionError):choices({'choices':items})
        frame=dict(ids=['cmpl-abc-6-a501','cmpl-abc-3-001a'],ranges={'cmpl-abc-6-a501':[0,4],'cmpl-abc-3-001a':[4,5]},count=5)
        self.assertEqual(join(frame,'cmpl-abc'),[6,3])
        with self.assertRaises(ValueError):join(frame,'cmpl-def')
        with self.assertRaises(AssertionError):join(dict(frame,count=6),'cmpl-abc')
