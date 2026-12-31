"""Declared linear families use real manifest data and CPU operands, never a mock permit."""
from hashlib import sha256
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from fault_injection.b3 import service_model_manifest as model, service_projection_plan as plans
from fault_injection.b3 import service_catalogue as c
from fault_injection.b3.bindings import adapters, config, declarations as decl
from fault_injection.b3.bindings.decoder import shared_norm, unit_weight, gate_input
from fault_injection.b3.bindings.linear import dimensions, layout
from fault_injection.b3.bindings.outputs import check_softcap
from fault_injection.b3.bindings.projections import private_previous, WriteSet
from fault_injection.b3.bindings.single import policy_for, authorize
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.service_scale_history import History
from fault_injection.b3.service_projection import Projection
from fault_injection.b3.service_projection_dispatch import independent_readers
from fault_injection.b3.service_projection_snapshots import snapshot_fields
from fault_injection.b3.service_snapshot_budget import Region
from fault_injection.b3.service_snapshot_ownership import Owners
from fault_injection.b3.service_visual_read import PatchCall
from dcatpfi_tools import service_replicas as replicas
from dcatpfi_tools import service_paired_commands as export
from dcatpfi_tools.b3_public_names import service_export_names


def document(fmt):
    path=Path(__file__).resolve().parents[2]/'models'/('muse15_'+fmt+'.model.json')
    return json.loads(path.read_bytes())


def operands():
    scale=torch.linspace(.5,1,8,dtype=torch.bfloat16)
    return NS(weight_scale=scale,weight_scale_fp32=scale.float(),weight_offset=torch.zeros_like(scale),
              weight=torch.ones((4,8),dtype=torch.int8),output_partition_sizes=[4,2,2])


class Declaration(unittest.TestCase):
    def setUp(self):
        from test_projection_manifest_cli import resource
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name).resolve()
        for f in (model._pin,config._load,plans.bundled):
            f.cache_clear()
            self.addCleanup(f.cache_clear)
        self.enterContext(patch.object(plans,'checked_resource',side_effect=resource))
        self.enterContext(patch.dict(os.environ))

    def select(self,doc):
        raw=model.encode(doc)
        (self.base/'model.json').write_bytes(raw)
        cfg=self.base/'config.json'
        cfg.write_text(json.dumps(dict(model='model.json',model_sha256=sha256(raw).hexdigest())))
        os.environ['DCAT_CONFIG']=str(cfg)
        return model.service(check_request=True)

    def check_export(self,fmt,count,projections):
        doc=document(fmt)
        doc['profile']='custom_dense'
        release=self.select(doc).release
        self.assertEqual(release.family,'dense')
        rows=export.records(service_export_names())
        self.assertEqual(len(rows),count)
        self.assertEqual(sum(row['role']=='projection' for row in rows),projections)
        self.assertEqual(len(decl.catalogue(doc)),45)
        for entry in ('dcat','registry'):
            self.assertEqual(len({tuple(x) for row in rows for x in row[entry].values()}),3*count)
        for r in rows:
            self.assertNotIn('--allow-restart',r['dcat']['enable'])
            self.assertNotIn(r['role'],('alias','expert_routing','expert_capacity'))
            self.assertNotEqual(r['rows'][0],17)
            if r['role']!='sampler':
                description=c.describe(r['internal'],'dense')
                self.assertEqual(description['consumer'],doc['layer_roles']['roles'][r['role']]['reader'])
        return rows

    def test_w8a8_cli(self):
        rows=self.check_export('w8a8',40,13)
        self.assertEqual([r['public'] for r in rows if r['role']=='matmul_inputs'],['matmul.accumulation_range'])

    def test_bf16_cli(self):
        rows=self.check_export('bf16',30,3)
        self.assertEqual([r['public'] for r in rows if r['role']=='projection'],['matmul.fused_cast_boundary','projection.input_buffer_swap','projection.input_fp16_cast'])
        self.assertTrue(any(r['role']=='matmul_inputs' for r in rows))

    def test_manifest_branches(self):
        doc=document('w8a8')
        points=list(decl.projection_paths(doc))
        self.assertEqual((len(points),sum(len(f['components']) for f,_,_ in points)),(260,416))
        self.assertEqual(doc['layer_roles']['layer_types']['full_attention'],'global_nope')
        rotary=adapters.points(doc,c.ROTARY)
        self.assertEqual(len(rotary),39)
        self.assertFalse(any(int(p.split('.')[2])%4==3 for p in rotary))
        self.assertEqual(adapters.points(doc,c.ALIAS),())
        self.assertEqual(len(adapters.points(doc,c.MAIN_CACHE)),52)
        self.assertEqual(len(adapters.points(doc,c.PROJECTION)),260)
        doc['identity'][0]['architecture']='MyNewForConditionalGeneration'
        self.assertEqual(self.select(doc).release.family,'dense')

    def test_wrong_consumer_and_nope_rejected(self):
        for path,key,value in [(('layer_types',),'full_attention','indexed_attention'),
                               (('roles','norm'),'adapters',['dense_swiglu']),
                               (('roles','norm'),'reader','custom.module.fn')]:
            doc=document('w8a8')
            target=doc['layer_roles']
            for k in path:target=target[k]
            target[key]=value
            with self.assertRaises(ValueError):
                decl.validate(doc)

    def test_registered_null_or_blocked(self):
        doc=document('w8a8')
        table=decl.catalogue(doc)
        self.assertEqual(sum(r['status']=='blocked' for r in table.values()),0)
        self.assertEqual(sum(r['status']=='not_applicable' for r in table.values()),5)
        bf=decl.catalogue(document('bf16'))
        self.assertEqual(sum(r['reason']=='INTEGER_PROJECTION_REQUIRED' for r in bf.values()),10)
        doc['layer_roles']['roles']['alias']={'status':'blocked','reason':'NO_STATE'}
        self.assertEqual(decl.catalogue(doc)[c.ALIAS_NAME]['reason'],'NO_STATE')

    def test_missing_qkv_fields(self):
        fields={}
        desc={}
        for part in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.gate_proj',
                     'self_attn.o_proj','mlp.up_proj','mlp.gate_proj','mlp.down_proj'):
            p='language_model.layers.0.'+part
            label=p if not part.startswith('mlp.') or part.endswith('down_proj') else 'language_model.layers.0.mlp.gate_up_proj'
            desc[label+'.weight']=decl.DYNAMIC
            for k in ('weight','weight_scale','weight_offset'):
                fields['model.'+p+'.'+k]='model.safetensors'
        self.assertEqual(decl.check_checkpoint(fields,desc,1),24)
        for source in (fields,desc):
            for k in list(source):
                if any(q+'_proj.' in k for q in 'qkv'):
                    value=source.pop(k)
                    with self.assertRaises(ValueError):
                        decl.check_checkpoint(fields,desc,1)
                    source[k]=value


class Geometry(unittest.TestCase):
    def test_tp_replication(self):
        for width in (2,4):
            heads=[decl.kv_partition(32,2,width,i) for i in range(width)]
            self.assertTrue(all(h['q']==32//width and h['kv']==1 for h in heads))
            self.assertEqual([x['heads'][0] for x in heads],[0,1] if width==2 else [0,0,1,1])
            self.assertEqual(heads[0]['replicas'],list(range(width//2)))
        for shape in ((32,2,3,0),(32,3,4,0),(32,2,4,4),(24,6,4,1)):
            with self.assertRaises(ValueError):
                decl.kv_partition(*shape)

    def test_budget(self):
        plan=document('w8a8')['projection']
        regions=[]
        for f in plan['families']:
            k,parts=dimensions(plan['geometry'],f,2)
            size=k*sum(parts)
            r=Region(f['role'],0,size,'int8','weight',backing=size)
            facts=policy_for('weight',[r])
            self.assertTrue(facts['within_scope'])
            self.assertIsNone(facts['object_limit'])
            self.assertEqual(facts['snapshot_bytes'],0)
            for flag in (False,True):
                self.assertEqual(authorize([dict(budget=facts)],flag),'NATIVE_RELOAD')
            for layer in range(4):
                for width,dtype in ((2,'bfloat16'),(4,'float32')):
                    n=sum(parts)*width
                    regions.append(Region(str(len(regions)),len(regions),n,dtype,'weight_scale',backing=n))
        facts=policy_for('weight_scale',regions)
        self.assertTrue(facts['within_scope'])
        self.assertAlmostEqual(facts['resident_bytes']/2**20,.86,places=2)

    def test_dense_tp_and_multiple_engines(self):
        for dp,width in ((1,2),(1,4),(3,2)):
            world=list(reversed(range(dp*width)))
            groups={i:world[i*width:(i+1)*width] for i in range(dp)}
            boots={r:str(r) for r in world}
            census=dict(apis=[0],api_count=1,phase='startup',run='run',lb='internal',
                        tp=groups,width=width,ep=None,boots=boots)
            ids=[]
            for e,tp in groups.items():
                for j,r in enumerate(tp):
                    rep=dict(world=world,tp=tp,dp=[g[j] for g in groups.values()],ep=None,rank=r,
                             worker_rank=j,engine=e,run='run')
                    ids.append(dict(rank=r,tp=tp,ep=None,boot=boots[r],replica=rep))
            owner=Owners.bind(census,ids)
            self.assertIsNone(owner.ep)
            self.assertEqual(owner.members,tuple(world))
            ids[-1]['replica']['ep']=world
            with self.assertRaises(ValueError):Owners.bind(census,ids)

    def test_dense_never_looks_up_ep(self):
        from fault_injection.b3 import service_worker as worker
        pc=NS(tensor_parallel_size=2,data_parallel_size=1,data_parallel_rank=0,enable_expert_parallel=False)
        tp=NS(ranks=[1,0],rank=0,rank_in_group=1,world_size=2)
        dp=NS(ranks=[0],rank=0,rank_in_group=0,world_size=1)
        state=NS(get_world_group=lambda:tp,get_tp_group=lambda:tp,get_dp_group=lambda:dp,
                 get_ep_group=lambda:self.fail('EP requested for Dense'))
        runner=NS(vllm_config=NS(parallel_config=pc))
        with patch.dict(sys.modules,{'vllm.distributed.parallel_state':state}), \
             patch.object(replicas,'layout',return_value=('linear',2)), \
             patch.object(replicas,'launch',return_value='run'), \
             patch.object(worker,'deployment',return_value={}):
            rep=replicas.observed_groups(1,pc,tp,tp,dp,None)
            obj=NS(rank=1,model_runner=runner,_dcat_service_identity=dict(replica=rep,runtime={},boot='here'))
            row=replicas.observe(obj,'status',dict(boots={'0':'here'}))
            self.assertEqual(row['rank'],0)
            self.assertIsNone(rep['ep'])
            self.assertEqual(rep['tp'],[1,0])
            with self.assertRaises(ValueError):
                replicas.observed_groups(1,pc,tp,tp,dp,tp)

    def test_scale_layout_and_offset(self):
        m=operands()
        layout(m,(4,(4,2,2)),True)
        m.weight_offset[0]=1
        layout(m,(4,(4,2,2)),True)
        m.weight_offset[0]=float('nan')
        with self.assertRaisesRegex(ValueError,'W8A8_OFFSET_NONFINITE'):
            layout(m,(4,(4,2,2)),True)
        m.weight_offset.zero_()
        m.weight_scale_fp32[1]=.1
        with self.assertRaisesRegex(ValueError,'W8A8_SCALE'):layout(m,(4,(4,2,2)),True)


class ReadEdges(unittest.TestCase):
    def test_private_linear(self):
        hidden=torch.arange(40,dtype=torch.bfloat16).view(5,8)
        original=hidden.clone()
        x,count=private_previous(hidden,(Span('a',0,1),Span('b',1,4)))
        self.assertEqual(count,1)
        self.assertNotEqual(x.data_ptr(),hidden.data_ptr())
        self.assertTrue(torch.equal(x[3],original[2]))
        self.assertTrue(torch.equal(hidden,original))
        self.assertTrue(torch.equal(x[[0,1,2,4]],original[[0,1,2,4]]))

    def test_swiglu_up_and_padding_preserved(self):
        x=torch.full((3,20),-1.75,dtype=torch.bfloat16)
        y=gate_input(x,[Span('s',0,2)])
        self.assertTrue((y[:2,:10]==-1).all())
        self.assertTrue(torch.equal(x[:,10:],y[:,10:]))
        self.assertTrue((x==-1.75).all() and torch.equal(x[-1],y[-1]))

    def test_q_then_k(self):
        for h in (8,16):
            for weight in (None,torch.ones(128)):
                norm=torch.nn.Module()
                norm.register_buffer('weight',weight,persistent=False)
                norm.variance_epsilon=1e-6
                for mode in ('norm_output','variance_under','variance_over'):
                    f=dict(index=0,tokens=2,width=128,heads=(h,1),spans=[Span('q',0,2)])
                    spec=c.TEXT_MODES[mode]
                    x=torch.ones(2*h,128,dtype=torch.bfloat16)
                    y=shared_norm(x,x,norm,f,spec)
                    self.assertTrue(f['changed'])
                    self.assertTrue((x==1).all())
                    k=x[:2]
                    self.assertIs(shared_norm(k,k,norm,f,spec),k)
                    with self.assertRaises(ValueError):shared_norm(k,k,norm,f,spec)
                    with self.assertRaises(ValueError):shared_norm(k,k,norm,dict(f,index=0),spec)

    def test_no_parameter_or_nonunit_buffer(self):
        norm=torch.nn.Module()
        norm.register_buffer('weight',torch.ones(8))
        with self.assertRaises(ValueError):unit_weight(norm,8)
        norm.register_buffer('weight',torch.zeros(8),persistent=False)
        with self.assertRaises(ValueError):unit_weight(norm,8)

    def test_single_history(self):
        edges=independent_readers(('a','b'))
        h=History(edges,2)
        slots=dict(request_ids=['r'],request_to_state_slot={'r':0})
        for i in range(2):
            spans=(Span('r',0,2),)
            h.prepare(NS(positions=torch.arange(i*2,i*2+2)),slots,spans,1)
            for name,scale in (('a',1.),('b',100.)):
                src=torch.tensor([i*2+1,i*2+2])*scale
                read=h.plan(name,src,spans,1)
                self.assertTrue(torch.equal(read.operand,torch.tensor([max(i*2,1),i*2+1])*scale))
            h.commit()
        self.assertEqual(h.report()['producers']['a']['single_steps'],2)
        h.clear()
        self.assertEqual(h.report()['retained'],0)
        with self.assertRaises(ValueError):independent_readers(('a','a'))

    def test_snapshot_and_readback(self):
        items=[(str(i),operands()) for i in range(20)]
        readers=[dict(path=p,adapter='packed_dynamic_linear') for p,_ in items]
        scope=dict(reader_kind='independent_linear',readers=readers)
        self.assertEqual(len(snapshot_fields(scope,'weight_scale')[2]),40)
        old=[(x.weight_scale.clone(),x.weight_scale_fp32.clone()) for _,x in items]
        spec=next(s for s in c.CONTRACTS.values() if s.mode=='weight_scale')
        ws=WriteSet(items,Projection('weight_scale',spec.gain),False)
        ws.install()
        for (_,m),(a,b) in zip(items,old):
            self.assertFalse(torch.equal(a,m.weight_scale))
            self.assertFalse(torch.equal(b,m.weight_scale_fp32))
        ws.restore()
        self.assertEqual(len(ws.restored),40)
        for (_,m),(a,b) in zip(items,old):
            self.assertTrue(torch.equal(a,m.weight_scale))
            self.assertTrue(torch.equal(b,m.weight_scale_fp32))

    def test_softcap_stages(self):
        local=torch.zeros(2,8)
        local[1,0]=float('inf')
        joined=torch.cat([local,local],dim=-1)
        after=20*torch.tanh(joined*.19611613513818404/20)
        info=check_softcap(local,joined,after,[1],2,20)
        self.assertEqual(info,dict(local_projection=1,raw_logits=2,after_softcap=2,cap=20))
        for i in range(3):
            values=[local,joined,after]
            values[i]=torch.zeros_like(values[i])
            with self.assertRaises(ValueError):check_softcap(*values,[1],2,20)

    def test_bias_free_linear(self):
        m=torch.nn.Linear(7,4,bias=False)
        for shape in ((9,7),(1,9,7)):
            for mode,gain in (('image_previous',1),('patch_input_e4m3fn',3)):
                x=torch.arange(63,dtype=torch.float32).reshape(shape)/5
                original=x.clone()
                call=PatchCall(m,(Span('a',0,9),),mode,gain,convolution=False,measure=True)
                y=call.project(torch.nn.functional.linear,x,m.weight)
                self.assertEqual(y.shape,(*shape[:-1],4))
                self.assertEqual(call.metrics['patches'],9)
                self.assertTrue(torch.equal(x,original))
                self.assertFalse(torch.equal(y,m(x)))
        call=PatchCall(m,(Span('a',0,9),),'image_previous',1,convolution=False,measure=True)
        with self.assertRaises(ValueError):call.project(torch.nn.functional.linear,torch.ones(2,9,7),m.weight)


class LiveCall(unittest.TestCase):
    def test_real_position_add_then_ln(self):
        from fault_injection.b3.bindings.execution import LinearBinding
        from fault_injection.b3.bindings.linear import Target
        from fault_injection.b3.service_visual_site import linear_patch

        class Vision(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1_linear=torch.nn.Linear(1176,1536,bias=False,dtype=torch.bfloat16)
                self.ln_pre=torch.nn.LayerNorm(1536,dtype=torch.bfloat16)

            def forward(self,pixels,position):
                hidden=torch.cat([self.conv1_linear(x) for x in pixels.split([2,4])])
                return self.ln_pre(hidden+position)

        tower=Vision().eval()
        runner=NS(model=tower)
        linear_patch(tower,tower.conv1_linear)
        p='conv1_linear'
        model=torch.nn.Module()
        model.vision_encoder=tower
        runner.model=model
        items=(('vision_encoder.'+p,tower.conv1_linear),)
        from fault_injection.b3.bindings.linear import pointers
        target=Target(items,c.PATCH_PREVIOUS,(0,1),0,{},False,pointers(items))
        binding=LinearBinding(runner,target,None,c.CONTRACTS[c.PATCH_PREVIOUS])
        x=torch.randn(6,1176,dtype=torch.bfloat16)
        pos=torch.randn(6,1536,dtype=torch.bfloat16)
        with torch.inference_mode():
            before=tower(x,pos)
            binding.attach()
            try:
                during=tower(x,pos)
            finally:
                binding.detach()
            self.assertTrue(torch.equal(tower(x,pos),before))
        self.assertTrue(torch.equal(before[[0,2,3,4]],during[[0,2,3,4]]))
        self.assertFalse(torch.equal(before[[1,5]],during[[1,5]]))
        self.assertEqual(binding.counts['position_ln_pre'],1)
        self.assertEqual(binding.counts['pairs'],2)
        self.assertTrue(binding.report()['idle'])
        tower.conv1_linear=torch.nn.Linear(1176,1536,dtype=torch.bfloat16).eval()
        linear_patch(tower,tower.conv1_linear)
        with self.assertRaises(ValueError):
            linear_patch(tower,torch.nn.Linear(1176,1536).eval())

    def test_qkv_shapes(self):
        plan=document('w8a8')['projection']
        qkv=plan['families'][0]
        self.assertEqual(dimensions(plan['geometry'],qkv,2),(6656,(2048,128,128)))
        self.assertEqual(dimensions(plan['geometry'],qkv,4),(6656,(1024,128,128)))

    def test_pause_cache_argument(self):
        from fault_injection.b3.bindings.interfaces import review,edge
        class Endpoint:
            def pause(self,mode,clear_cache):
                return self.pause_scheduler(mode,clear_cache,reset_mm_cache=mode!='keep')

            def swapped(self,mode,clear_cache):
                return self.pause_scheduler(clear_cache,mode,reset_mm_cache=mode!='keep')

        expectation=edge('self mode clear_cache',
                         'self.pause_scheduler(mode, clear_cache, reset_mm_cache=mode != "keep")')
        review(Endpoint.pause,expectation)
        with self.assertRaisesRegex(ValueError,'METHOD_CONSUMER'):
            review(Endpoint.swapped,expectation)
