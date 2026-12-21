"""Four physical Q/K partitions. Only framework bindings and hardware are CPU substitutes."""
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dcatpfi_tools import service_dedicated_worker as dw
from dcatpfi_tools.service_dedicated import PairedControl
from fault_injection.b3 import service_text_replica as adapter
from fault_injection.b3.service_snapshot_ownership import Owners
from fault_injection.b3.service_worker import Binding
from test_service_replicas import MockCore, parallel

text=adapter.text


class AscendGemmaRMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weight',torch.full((256,),.25,dtype=torch.bfloat16))
        self.variance_epsilon=1e-6

    def _forward_method(self,x):
        y=x.float()
        return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+self.variance_epsilon)
                *(1+self.weight.float())).to(x.dtype)

    forward_oot=_forward_method

    def forward(self,x):
        return self._forward_method(x)


class _Qwen4ExpPreparedRotaryEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('cos_sin_cache',torch.arange(4100).remainder(17).view(-1,1)
                             .repeat(1,64).to(torch.bfloat16))

    def forward(self,positions,query,key):
        return self._forward_prepared(positions,query,key)

    def _forward_prepared(self,positions,query,key):
        self.actual=self._prepared_cos_sin
        self.received=query.clone()
        if self.fail:
            raise RuntimeError('ROTARY_BACKEND')
        return query+self.actual[:,0:1],key


class NextAttention(nn.Module):
    def _project_qkv_gate(self,qkv,positions):
        q=self.q_norm(qkv)
        return self.rotary_emb(positions,q.flatten(1),qkv[:,0])


class Owner(NextAttention):
    def __init__(self,width):
        super().__init__()
        self.rotary_emb=_Qwen4ExpPreparedRotaryEmbedding()
        self.q_norm=AscendGemmaRMSNorm()
        self.k_norm=nn.Identity()
        self.num_heads,self.num_kv_heads,self.head_dim=16//width,2//width,256
        self.use_fused_qk_norm_rope_gate=False
        self.fuse_indexer_projection=self.use_fused_qsa_prepare=False
        self.fused=self.rotary_emb.fail=False

    def forward(self,positions,hidden_states):
        return self._project_qkv_gate(hidden_states,positions)

    def _main_fused_norm_rope_eligible(self,qkv,positions):
        return self.fused

    def _project_qkv_gate(self,qkv,positions,gate_out=None):
        if self._main_fused_norm_rope_eligible(qkv,positions):
            return qkv,None
        return super()._project_qkv_gate(qkv,positions)


class Runner:
    __module__='vllm_ascend.worker.v2.model_runner'
    batch_sharder=None
    execute_model_state=None

    def __init__(self,width,dp):
        self.model=nn.Module()
        parent=self.model
        for attr in text.OWNER.split('.')[:-1]:
            if attr=='layers':
                parent.add_module(attr,nn.ModuleList(nn.Module() for _ in range(4)))
            elif not hasattr(parent,attr):
                parent.add_module(attr,nn.Module())
            parent=getattr(parent,attr)
        self.owner=Owner(width)
        parent.add_module(text.OWNER.split('.')[-1],self.owner)
        mc=NS(enforce_eager=True,max_model_len=1048576,
            hf_config=NS(model_type='qwen4_exp',architectures=['Qwen4MoeForConditionalGeneration']),
            hf_text_config=NS(model_type='qwen4_exp_text',num_attention_heads=16,num_key_value_heads=2,head_dim=256,
                layer_types=['linear_attention']*3+['indexed_attention'],num_hidden_layers=4))
        self.vllm_config=NS(model_config=mc,parallel_config=parallel(width,dp),lora_config=None,
            kv_transfer_config=None,speculative_config=None,cache_config=NS(enable_prefix_caching=True),
            scheduler_config=NS(async_scheduling=True,max_num_seqs=32,max_num_batched_tokens=4096))

    def prepare_inputs(self,s):
        planned=s.num_scheduled_tokens
        slots=np.arange(len(planned))+s.slot
        self.req_states=NS(req_id_to_index={k:int(i) for k,i in zip(planned,slots)})
        return NS(num_reqs=len(planned),req_ids=list(planned),num_tokens=sum(planned.values()),
                  num_draft_tokens=0,idx_mapping_np=slots,num_scheduled_tokens=np.array(list(planned.values())),
                  query_start_loc_np=np.cumsum([0,*planned.values()]))

    def execute_model(self,s,dummy_run=False,is_profile=False):
        self.prepare_inputs(s)
        if not s.total_num_scheduled_tokens:
            return None
        rot=self.owner.rotary_emb
        p=torch.tensor(s.positions+[0])
        self.actual=rot._prepared_cos_sin=rot.cos_sin_cache[p]
        x=torch.ones(len(p),self.owner.num_heads,256,dtype=torch.bfloat16)
        # A shared module outside the selected projection must remain untouched.
        self.unrelated=self.owner.q_norm(x)
        if getattr(self,'joint',False):
            if self.joint=='probe':
                self.owner._main_fused_norm_rope_eligible(x,p)
            return self.owner._project_qkv_indexer_gate(x,p,None)
        if hasattr(self,'calls'):
            for owner in self.calls:
                owner.rotary_emb._prepared_cos_sin=self.actual
            return [owner._project_qkv_gate(x,p) for owner in self.calls]
        return self.owner._project_qkv_gate(x,p)


def bind_many(case, indexes=(0,2,3)):
    """Non-periodic effective layer types. The three attention owners share one rotary reader."""
    case.review_axis(['indexed_attention' if j in indexes else 'linear_attention' for j in range(4)])
    for i,r in enumerate(case.runners):
        cfg=r.vllm_config.model_config.hf_text_config
        owners=[]
        for k in indexes:
            cfg.layer_types[k]='indexed_attention'
            layer=r.model.language_model.model.layers[k]
            if not hasattr(layer,'self_attn'):
                layer.self_attn=Owner(2)
                layer.self_attn.rotary_emb=r.owner.rotary_emb
            owners.append(layer.self_attn)
        r.calls=owners
        case.inv[i]=adapter.Inventory(r,case.ids[i])


def batch(key='seq',positions=(4095,4096,4097),slot=31):
    n=len(positions)
    return NS(num_scheduled_tokens={key:n} if n else {},total_num_scheduled_tokens=n,
              positions=list(positions),slot=slot)


def reviewed(owner,role):
    """Preserve the independent cache and attention fixtures' original wire format."""
    return dict(qsa=next(iter(text.PATHS)),hot=False,parent_fused=False,
        sources={**text.COMMON,**(text.NORM_DEPS if role==adapter.NORM else {})},consumer=role.reader('q4'))


def framework():
    base=NS(Qwen4ExpQSAAttention=NextAttention)
    op=NS(npu_gemma_rms_norm=lambda x,weight,variance_epsilon:x)
    return {text.QSA:NS(AscendQwen4ExpQSAAttention=Owner,upstream_qsa=base),text.QSA_BASE:base,
            text.UPSTREAM:NS(Qwen3NextAttention=NextAttention),text.CAPS:NS(),text.DEVICE:NS(),
            text.PREPARED:NS(_Qwen4ExpPreparedRotaryEmbedding=_Qwen4ExpPreparedRotaryEmbedding),
            text.DEVICE_OP:NS(DeviceOperator=op),text.CUSTOM:NS(CustomOp=AscendGemmaRMSNorm),
            text.LAYER:NS(DeviceOperator=op,AscendGemmaRMSNorm=AscendGemmaRMSNorm)}


@contextmanager
def framework_modules(replacements):
    """Restore just the framework doubles, keeping lazy product imports registered."""
    missing = object()
    saved = {name: sys.modules.get(name, missing) for name in replacements}
    try:
        sys.modules.update(replacements)
        yield
    finally:
        for name, module in saved.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class FrameworkModules(unittest.TestCase):
    def test_nested_cleanup_preserves_lazy_imports(self):
        original, nested, late = NS(), NS(), NS()
        key = '_dcat_fixture_device'
        other = '_dcat_fixture_deferred'
        self.assertNotIn(key, sys.modules)
        self.assertNotIn(other, sys.modules)
        self.addCleanup(sys.modules.pop, key, None)
        self.addCleanup(sys.modules.pop, other, None)
        with framework_modules({key: original}):
            with self.assertRaisesRegex(ValueError, 'stop'):
                with framework_modules({key: nested}):
                    self.assertIs(sys.modules[key], nested)
                    sys.modules[other] = late
                    raise ValueError('stop')
            self.assertIs(sys.modules[key], original)
        self.assertNotIn(key, sys.modules)
        self.assertIs(sys.modules.get(other), late)


class Replica(unittest.TestCase):
    def setUp(self):
        self.temp=Path(self.enterContext(TemporaryDirectory())).resolve()/'permit.json'
        self.addCleanup(lambda:self.temp.chmod(0o600) if self.temp.exists() else None)
        self.enterContext(patch.dict(os.environ,DCAT_SERVICE_PROFILE='q4',DCAT_DISCOVERY_RUN_ID='c'*32,
            DCAT_DEDICATED_DP='isolated-q4-2x2',DCAT_DEDICATED_TASK='q4-dp-text',
            DCAT_SERVICE_TRIAL_FILE=str(self.temp)))
        self.enterContext(framework_modules(framework()))
        # Use the checked installed resource off-repo, or the development copy in source tests.
        if Path(adapter.__file__).resolve() == (Path(__file__).resolve().parents[2] /
                                                 'fault_injection/b3/service_text_replica.py'):
            resource=Path(adapter.__file__).with_name('layer_roles.json').read_bytes()
            from hashlib import sha256
            self.enterContext(patch.object(adapter.roles,'rules',return_value=(
                sha256(resource).hexdigest(),json.loads(resource)['models'])))
        self.enterContext(patch.object(adapter,'runner_signature',lambda runner,**kw:inspect.signature(runner.execute_model)))
        self.enterContext(patch.object(text,'capability_state',return_value=(None,False)))
        self.dispatch=self.enterContext(patch.object(text,'dispatch',wraps=text.dispatch))
        self.review_axis(['linear_attention']*3+['indexed_attention'])
        self.group(2)

    def review_axis(self,kinds):
        expected=dict(num_hidden_layers=len(kinds),layer_types=kinds)
        self.enterContext(patch.object(adapter.roles,'reference',return_value=('a'*64,expected)))

    def group(self,width):
        core=MockCore(width)
        self.runners=[Runner(width,e) for e in range(2) for _ in range(width)]
        self.ids=[core.worker(e,k,'identity',{})['identity'] for e in range(2) for k in range(width)]
        for runner,x in zip(self.runners,self.ids):
            x['software']['sha256']='b'*64
            x['runtime']=adapter.deployment(runner)
        self.rank=tuple(x['rank'] for x in self.ids)
        self.boots={str(x['rank']):x['boot'] for x in self.ids}
        census=dict(api_count=1,apis=[0],phase='startup',lb='internal',width=width,run='c'*32,
            boots={x['rank']:x['boot'] for x in self.ids},ep=self.ids[0]['ep'],
            tp={i:self.ids[width*i]['tp'] for i in range(2)})
        self.owners=Owners.bind(census,self.ids)
        self.inv=[adapter.Inventory(r,x) for r,x in zip(self.runners,self.ids)]

    def review(self,name):
        rows=[i.discovery([name])[name] for i in self.inv]
        self.assertTrue(all(x['candidate_only'] for x in rows),rows)
        adapter.verify_sites(rows,self.owners,self.ids,name)
        return rows

    def grant(self,name):
        rows=self.review(name)
        permit=dict(scope='isolated-development',expires=int(time.time())+600,boots=self.boots,
                    targets={name:{str(x['rank']):x['witness'] for x in rows}})
        if self.temp.exists():
            self.temp.chmod(0o600)
        self.temp.write_text(json.dumps(permit))
        self.temp.chmod(0o400)
        return rows

    def bind(self,name,i):
        inv=self.inv[i]
        record,target,cls=inv.resolve(name,self.boots)
        b=Binding(self.runners[i],target,cls,inv,role=adapter.TEXT_CONTRACTS[name].role)
        b.site=record['site']
        stamp=dict(service=self.owners.service,owner='dcat-'+'a'*32,generation=1,action='enable')
        self.assertTrue(b.step('drained',stamp,name)['ready'])
        self.assertTrue(b.step('applied',stamp,name)['armed'])
        self.assertTrue(b.matches())
        def cleanup():
            if b.key:
                b.step('applied',dict(stamp,action='disable'),name)
        self.addCleanup(cleanup)
        return b,dict(stamp,action='disable')

    def test_all_paths(self):
        for name,spec in adapter.TEXT_CONTRACTS.items():
            self.grant(name)
            for i,r in enumerate(self.runners):
                b,stop=self.bind(name,i)
                for _ in range(2):
                    r.execute_model(batch(str(i//2)))
                    rot=r.owner.rotary_emb
                    self.assertIs(rot._prepared_cos_sin,r.actual)
                    if spec.role==adapter.ROTARY:
                        indices=[4095,4095,4095] if spec.mode=='position_clip' else [4094,4095,4096]
                        self.assertTrue(torch.equal(rot.actual[:3],rot.cos_sin_cache[indices]))
                        self.assertTrue(torch.equal(rot.actual[3],r.actual[3]))
                    else:
                        self.assertFalse(torch.equal(rot.received[0],r.unrelated[0].flatten()))
                        self.assertTrue(torch.equal(rot.received[3],r.unrelated[3].flatten()))
                r.execute_model(batch(),dummy_run=True)
                r.execute_model(batch(positions=()))
                data=b.snapshot()
                self.assertEqual(data['readers'],2)
                self.assertEqual(data['attempts']['hits'],2)
                self.assertEqual(data['replica_axis']['dummy'],1)
                self.assertEqual(data['replica_axis']['no_forward'],1)
                self.assertEqual(data['replica_axis']['steps'][0]['slots'],[31])
                self.assertTrue(b.step('drained',stop,name)['ready'])
                self.assertTrue(b.step('applied',stop,name)['bytes_verified'])
                self.assertTrue(b.audit()['idle_audit'])
        self.assertEqual(self.dispatch.call_count,8)

    def test_scope_has_one_runner_one_shared_reader_and_audit_per_writer(self):
        bind_many(self)
        name='b3.row18.norm_output'
        rows=self.grant(name)
        paths=rows[0]['dispatch']['paths']
        self.assertEqual(len(paths),3)
        self.assertEqual([p.split('.')[3] for p in paths],['0','2','3'])
        r=self.runners[0]
        from fault_injection.b3.service_text_plan import TextSession
        inv=self.inv[0]
        facts,target,cls=inv.resolve(name,self.boots)
        b=Binding(r,target,cls,inv,role=adapter.NORM)
        b.site=facts['site']
        session=TextSession.select(name,b)
        stamp=dict(service=self.owners.service,owner='dcat-'+'a'*32,generation=1,action='enable')
        session.step('drained',stamp,name,operation='on')
        session.step('applied',stamp,name,operation='on')
        try:
            slots=session.plan.branches[0].writers
            self.assertEqual(sum(1 for k in slots if k[0]==id(r)),2)
            self.assertEqual(sum(1 for k in slots if k[0]==id(r.owner.rotary_emb)),1)
            with patch.object(text,'dispatch',side_effect=AssertionError('rediscovery')):
                for _ in range(adapter.MAX_STEPS+2):
                    r.execute_model(batch())
            state=session.worker_status()
            self.assertEqual(state['replica_axis']['omitted'],2)
            self.assertEqual([p['site'] for p in state['points']],paths)
            self.assertEqual([p['reads'] for p in state['points']],[adapter.MAX_STEPS+2]*3)
            self.assertEqual(state['attempts']['hits'],3*(adapter.MAX_STEPS+2))
            self.assertFalse(state['first_failure'])
        finally:
            result=session.step('rolled_back',stamp,name,operation='on')
        self.assertTrue(result['bytes_verified'])
        self.assertEqual(len(result['operands']['by_site']),3)
        self.assertNotIn('forward',vars(r.owner.rotary_emb))
        for a in r.calls:
            self.assertNotIn('forward',vars(a.q_norm))
            self.assertNotIn('_project_qkv_gate',vars(a))

    def test_single_point_permit_cannot_follow_expansion_in_same_boot(self):
        name='b3.row18.norm_output'
        old=self.grant(name)
        bind_many(self)
        new=self.review(name)
        for inv,r,old_row,new_row in zip(self.inv,self.runners,old,new,strict=True):
            self.assertEqual(old_row['boot'],new_row['boot'])
            self.assertNotEqual(old_row['witness'],new_row['witness'])
            with self.assertRaisesRegex(ValueError,'SERVICE_TRIAL_TARGET'):
                inv.resolve(name,self.boots)
            self.assertNotIn('execute_model',vars(r))
            for a in r.calls:
                self.assertNotIn('forward',vars(a.q_norm))
        self.grant(name)
        for inv,row in zip(self.inv,new,strict=True):
            facts,target,_=inv.resolve(name,self.boots)
            self.assertEqual(len(target),3)
            self.assertEqual(facts['witness'],row['witness'])

    def test_missing_layer_changed_role_or_duplicate_owner(self):
        bind_many(self)
        name='b3.row18.norm_output'
        rows=self.grant(name)
        broken=deepcopy(rows)
        for point in broken:
            point['dispatch']['paths'].pop()
        with self.assertRaisesRegex(ValueError,'TEXT_SCOPE'):
            adapter.verify_sites(broken,self.owners,self.ids,name)
        r=self.runners[0]
        cfg=r.vllm_config.model_config.hf_text_config
        with patch.object(cfg,'layer_types',['linear_attention']*4):
            with self.assertRaisesRegex(ValueError,'TEXT_BINDING_DRIFT'):
                self.inv[0].resolve(name,self.boots)
        with patch.object(r.model.language_model.model.layers[0],'self_attn',r.owner):
            new=adapter.Inventory(r,self.ids[0])
            self.assertIn('TEXT_OWNER_ALIAS',new.discovery([name])[name]['reason'])
        with patch.object(r.calls[0],'k_norm',r.calls[1].q_norm):
            with self.assertRaisesRegex(ValueError,'TEXT_BINDING_DRIFT'):
                self.inv[0].resolve(name,self.boots)
        with patch.object(cfg,'layer_types',['qwen_sparse_attention','linear_attention',
                                             'indexed_attention','indexed_attention']):
            other=adapter.Inventory(r,self.ids[0])
            self.assertEqual(other.target(name)[0]['dispatch']['paths'],rows[0]['dispatch']['paths'])
            self.assertEqual(other.discovery([name])[name]['reason'],'LAYER_AXIS_UNVERIFIED')
            with self.assertRaisesRegex(ValueError,'LAYER_AXIS_UNVERIFIED'):
                other.resolve(name,self.boots)
        with patch.object(cfg,'layer_types',['linear_attention','unknown','indexed_attention','indexed_attention']):
            other=adapter.Inventory(r,self.ids[0])
            self.assertIn('LAYER_TYPES',other.discovery([name])[name]['reason'])

    def test_distinct_rotary_wrappers_share_tensor_only_within_one_audit(self):
        bind_many(self)
        r=self.runners[0]
        base=r.owner.rotary_emb
        for owner in r.calls[:-1]:
            wrapper=_Qwen4ExpPreparedRotaryEmbedding()
            wrapper.cos_sin_cache=base.cos_sin_cache
            wrapper.fail=False
            owner.rotary_emb=wrapper
        self.inv[0]=adapter.Inventory(r,self.ids[0])
        name='b3.row22.position_row_swap'
        self.grant(name)
        targets=self.inv[0].target(name)[1]
        with patch.object(text,'_hash',wraps=text._hash) as audit:
            before=adapter.ReplicaText.operands(targets)
            self.assertEqual(audit.call_count,1)
            self.assertEqual(len(before['by_site']),3)
            self.assertEqual(adapter.ReplicaText.operands(targets),before)
            self.assertEqual(audit.call_count,2)
        b,stop=self.bind(name,0)
        with patch.object(adapter,'local_spans',wraps=adapter.local_spans) as spans:
            r.execute_model(batch())
            self.assertEqual(spans.call_count,1)
        self.assertEqual(b.snapshot()['readers'],3)
        for wrapper in targets:
            self.assertIs(wrapper._prepared_cos_sin,r.actual)
            self.assertFalse(torch.equal(wrapper.actual,r.actual))
        self.assertTrue(b.step('applied',stop,name)['bytes_verified'])
        self.assertTrue(all('_forward_prepared' not in vars(w) for w in targets))

    def test_missing_and_duplicate_calls_do_not_pass(self):
        bind_many(self)
        name='b3.row18.norm_output'
        self.grant(name)
        for index,why in enumerate(('TEXT_REPLICA_NO_READER','TEXT_DUPLICATE_PROJECTION',
                                    'TEXT_PROJECTION_ORDER')):
            r=self.runners[index]
            b,stop=self.bind(name,index)
            calls=(r.calls[:2],r.calls+[r.calls[1]],r.calls[::-1])[index]
            with patch.object(r,'calls',calls):
                r.execute_model(batch())
            self.assertEqual(b.snapshot()['first_failure'],why)
            if index==2:
                self.assertEqual(b.snapshot()['readers'],0)
            self.assertEqual(b.snapshot()['attempts']['failed'],1)
            self.assertTrue(b.step('applied',stop,name)['bytes_verified'])

    def test_version_evidence_is_local_to_the_member_and_outside_the_permit(self):
        for name in ('b3.row18.norm_output','b3.row22.position_row_swap'):
            before=self.grant(name)
            deps={text.QSA,*text.COMMON}
            if adapter.TEXT_CONTRACTS[name].role==adapter.NORM:
                deps.update(text.NORM_DEPS)
            with patch('fault_injection.b3.service_qsa_input._digest',return_value='a'*64):
                other=adapter.Inventory(self.runners[2],self.ids[2])
            with patch('fault_injection.b3.service_qsa_input._digest',side_effect=AssertionError('rediscovery')):
                changed=other.resolve(name,self.boots)[0]
            self.assertEqual(set(changed['upstream']['unverified']),deps)
            self.assertEqual(changed['upstream']['measured'],dict.fromkeys(deps,'a'*64))
            self.assertIsNone(before[2]['upstream']['measured'][text.QSA])
            for key in ('dispatch','witness'):
                self.assertEqual(changed[key],before[2][key])
            after=list(before)
            after[2]=changed
            self.assertEqual(adapter.verify_sites(before,self.owners,self.ids,name),
                             adapter.verify_sites(after,self.owners,self.ids,name))
            for key,value in [('consumer','other'),('projection',{}),('interface','other')]:
                bad=deepcopy(after)
                bad[2]['dispatch'][key]=value
                bad[2]['witness']=adapter._witness(self.ids[2],bad[2])
                with self.assertRaises(ValueError):
                    adapter.verify_sites(bad,self.owners,self.ids,name)

    def test_changed_signature_missing_operator_alias_and_rebinding(self):
        r,x=self.runners[0],self.ids[0]
        normal='b3.row18.norm_output'
        row='b3.row22.position_row_swap'
        with patch.object(type(r.owner.rotary_emb),'forward',lambda self,positions,key,query:None):
            probe=adapter.Inventory(r,x).discovery([normal,row])
            self.assertTrue(all(v['reason'].startswith('TEXT_CALL:') for v in probe.values()))
        op=sys.modules[text.DEVICE_OP].DeviceOperator
        with patch.object(op,'npu_gemma_rms_norm',None):
            probe=adapter.Inventory(r,x).discovery([normal,row])
            self.assertFalse(probe[normal]['candidate_only'])
            self.assertTrue(probe[row]['candidate_only'])
            with self.assertRaisesRegex(ValueError,'TEXT_BINDING_DRIFT'):
                self.inv[0].target(normal)
        with patch.object(r.owner,'k_norm',r.owner.q_norm):
            self.assertEqual(adapter.Inventory(r,x).discovery([normal])[normal]['reason'],'TEXT_NORM_ALIAS')
        with patch.object(r.owner,'use_fused_qsa_prepare',True):
            with self.assertRaisesRegex(ValueError,'TEXT_BINDING_DRIFT'):
                self.inv[0].target(normal)

    def test_joint_preparation_bypasses_main_projection_without_counting_a_read(self):
        from fault_injection.b3.service_text_plan import TextSession
        calls=[]
        def joint(owner,projection,positions,gate_out,index_projection=None):
            calls.append(owner)
            return projection,None
        self.enterContext(patch.object(Owner,text.JOINT,joint,create=True))
        self.group(2)
        name='b3.row18.norm_output'
        self.grant(name)
        for i,joint_mode in enumerate(('fused_weight','probe')):
            runner,inv=self.runners[i],self.inv[i]
            facts,module,cls=inv.resolve(name,self.boots)
            binding=Binding(runner,module,cls,inv,role=adapter.NORM)
            binding.site=facts['site']
            session=TextSession.select(name,binding)
            stamp=dict(service=self.owners.service,owner='dcat-'+'a'*32,generation=1,action='enable')
            session.step('drained',stamp,name,operation='enable')
            session.step('applied',stamp,name,operation='enable')
            try:
                runner.execute_model(batch())
                runner.owner.fused=True
                runner.joint=joint_mode
                runner.execute_model(batch())
                current=session.worker_status()
                self.assertEqual(current['first_failure'],'TEXT_JOINT_REQUIRES_SEPARATE_CONSUMER')
                self.assertEqual((current['joint_steps'],current['fused_steps'],current['readers']),(1,1,1))
                self.assertEqual(current['attempts']['failed'],1)
                self.assertEqual(current['attempts']['hits'],1)
                self.assertEqual(current['missing'],0)
            finally:
                self.assertTrue(session.step('rolled_back',stamp,name,operation='enable')['idle_audit'])
            self.assertNotIn(text.JOINT,vars(runner.owner))
        self.assertEqual(calls,[r.owner for r in self.runners[:2]])

    def test_members_permit_replay_and_controller(self):
        self.assertEqual(tuple(dw.scope()),adapter.NAMES)
        name=adapter.NAMES[0]
        with self.assertRaisesRegex(ValueError,'READ_ONLY'):
            self.inv[2].resolve(name,self.boots)
        rows=self.grant(name)
        class Control:
            replicated_text=True
            single=False
            current=None
            identity=self.ids
            owners=self.owners
            members=self.rank
            boots=self.boots
            async def rpc(self,*_,**kw):
                return [dict(rank=r,sites={name:v}) for r,v in zip(self.members,rows)]
        result=asyncio.run(PairedControl.resolve(Control(),[name]))[name]
        self.assertEqual(self.inv[1].resolve(name,self.boots)[0]['permit'],result['permit'])
        for bad in (rows[:-1],rows[::-1],rows[:2]+rows[:2]):
            with self.assertRaises(ValueError):
                adapter.verify_sites(bad,self.owners,self.ids,name)
        for key,value in [('boot','other'),('site','wrong'),('ownership',rows[0]['ownership']),
                          ('replica',{'shape':[2]})]:
            changed=deepcopy(rows)
            changed[3][key]=value
            with self.assertRaises(ValueError):
                adapter.verify_sites(changed,self.owners,self.ids,name)

    def test_fusion_bypass_and_stale(self):
        name='b3.row6.position_clip'
        self.grant(name)
        b,stop=self.bind(name,0)
        r=self.runners[0]
        r.owner.fused=True
        r.execute_model(batch())
        self.assertEqual(b.snapshot()['attempts']['hits'],0)
        self.assertEqual(b.snapshot()['first_failure'],'TEXT_FUSED_REQUIRES_SEPARATE_CONSUMER')
        self.assertTrue(b.step('applied',stop,name)['restored'])
        r.owner.rotary_emb.cos_sin_cache=r.actual.clone()
        with self.assertRaisesRegex(ValueError,'BINDING_DRIFT'):
            self.inv[0].resolve(name,self.boots)

    def test_padding_and_read_failure(self):
        name='b3.row22.position_row_swap'
        self.grant(name)
        b,stop=self.bind(name,1)
        r=self.runners[1]
        rot=r.owner.rotary_emb
        rot.fail=True
        with self.assertRaisesRegex(RuntimeError,'ROTARY_BACKEND'):
            r.execute_model(batch())
        self.assertIs(rot._prepared_cos_sin,r.actual)
        self.assertEqual(b.snapshot()['attempts']['hits'],0)
        self.assertTrue(b.step('applied',stop,name)['restored'])

    def test_refuse_wrong_slots_and_profile(self):
        name=adapter.NAMES[1]
        self.grant(name)
        b,stop=self.bind(name,1)
        r=self.runners[1]
        with self.assertRaisesRegex(ValueError,'VALID_AXIS'):
            r.execute_model(batch(slot=32))
        with self.assertRaisesRegex(ValueError,'PROFILE'):
            r.execute_model(batch(),is_profile=True)
        self.assertEqual(b.snapshot()['attempts']['consumed'],0)
        self.assertTrue(b.step('applied',stop,name)['restored'])

    def test_measurement_and_stale_owner(self):
        for key in ('DCAT_QUANT_SAMPLE','DCAT_TP_PROFILE'):
            with patch.dict(os.environ,{key:'isolated'}),self.assertRaisesRegex(ValueError,'MEASUREMENT_SCOPE'):
                dw.scope()
        name='b3.row18.norm_output'
        self.grant(name)
        self.runners[0].owner._project_qkv_gate=lambda *args:None
        with self.assertRaisesRegex(ValueError,'BINDING_DRIFT'):
            self.inv[0].resolve(name,self.boots)
        self.ids[1]['replica']['ep']=self.ids[1]['ep'][::-1]
        with self.assertRaises(ValueError):
            self.inv[1].resolve(name,self.boots)

    def test_private_tp1_and_roll_back(self):
        with patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x1'):
            self.group(1)
            name='b3.row30.norm_variance_over'
            self.grant(name)
            first,stop=self.bind(name,0)
            self.runners[0].execute_model(batch(slot=0))
            second,stop2=self.bind(name,1)
            self.runners[1].execute_model(batch(positions=()))
            self.assertEqual(second.snapshot()['readers'],0)
            for b,s in ((first,stop),(second,stop2)):
                self.assertTrue(b.step('rolled_back',dict(s,action='enable'),name)['idle_audit'])
                self.assertIsNone(b.key)
                self.assertTrue(b.audit()['bytes_verified'])
