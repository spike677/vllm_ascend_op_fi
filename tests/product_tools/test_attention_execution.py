"""Run both installed entry paths through real Q4 attachment and reader hooks on CPU."""
import copy
import inspect
import unittest
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from fault_injection.b3 import service_attention_replica as a
from fault_injection.b3.service_qsa_input import QSA
from tools.service_validation import paired_text,paired_q4
from test_service_replicas import group
import test_text_execution as common
import test_text_replica as fixture


def combine_final(x,y):
    return x+y.repeat(1,2)


class HC(nn.Module):
    hc_count=2
    hyper_hidden_size=4096

    def combine(self,x,y):
        return sys.modules[a.destination.HC].combine_final(x,y)

    def combine_and_mix(self,x,y):
        return self.combine(x,y),None


def generic(q,key,value,indices,counts,blocks,**kw):
    # All keys and values are one. Normal attention is one at every causal row.
    out=kw['out']
    out.fill_(1)
    return out,None


class Backend:
    def forward(self):
        pass

    def _dispatch_qsa(self,layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens):
        q,caches,meta,pos,lengths=query,kv_cache,attn_metadata,logical_positions,seq_lens
        size=meta.num_actual_tokens
        output[size:].zero_()
        q,output=q[:size],output[:size]
        union=size==1
        groups=[int(k+1)//4 for k in pos] if not union else [(int(lengths[0])+3)//4]
        indices=torch.arange(max(groups),dtype=torch.int32).view(1,1,-1).expand(1,len(groups),-1)
        counts=torch.tensor([groups],dtype=torch.int32)
        mask=torch.zeros(1,1,4*max(groups),dtype=torch.uint8)
        mask[:,:,:int(lengths[0])]=1
        args=dict(softmax_scale=layer.head_dim**-0.5,out=output,layout_sparse_pattern=4,
                  layout_q='TND',layout_kv='PA_BBND',quant_mode=0,mask_mode=3 if union else 1,
                  residual_block_mode=0 if union else 1,cu_seqlens_q=torch.tensor([0,size]),
                  seqused_kv=lengths,block_table=meta.block_table,attn_mask=mask)
        return sys.modules[a.replay.GBSA].generic_block_sparse_attention(
                  q,*caches,indices,counts,[8,4] if union else [1,4],**args)[0]


class Attention(fixture.Owner):
    attn_output_gate=True
    layer_name='qsa'

    def __init__(self,width):
        super().__init__(width)
        self.indexer=NS(skip_topk=False,compress_ratio=4)
        self.impl=Backend()
        self.o_proj=nn.Identity()

    def forward(self,pos):
        live=len(pos)
        n=live+live%2
        meta=NS(num_actual_tokens=live,block_table=torch.tensor([[1]]))
        q=torch.ones(n,self.num_heads,256,dtype=torch.bfloat16)
        k=torch.ones(2,128,self.num_kv_heads,256,dtype=q.dtype)
        x=torch.empty_like(q)
        self.impl._dispatch_qsa(self,q,(k,k.clone()),meta,x,
                           torch.zeros_like(pos),pos,pos[-1:]+1)
        y=x.flatten(1)
        if getattr(self,'hot',False):
            torch.ops.vllm.qwen4_exp_ascend_qsa_sigmoid_mul_(y,torch.zeros_like(y),n)
            return self.o_proj(y)
        return self.o_proj(y*torch.sigmoid(torch.zeros_like(y)))


class Layer(nn.Module):
    use_hc_sequence_parallel=False
    def __init__(self,width):
        super().__init__()
        self.self_attn=Attention(width)
        self.attn_hyper_connection=HC()
        self.mlp_hyper_connection=HC()

    def forward(self,pos):
        n=len(pos)
        x=torch.zeros(n+n%2,4096,dtype=torch.bfloat16)
        old,_=self.attn_hyper_connection.combine_and_mix(x,x[:,:2048])
        old[n:,:8]=float('nan')
        old[n:,8:24]=-0.
        before=old.view(torch.int16).clone()
        value=self.self_attn(pos)
        result=self.mlp_hyper_connection.combine_and_mix(old,value[:,:2048].clone())[0]
        assert torch.equal(before,old.view(torch.int16))
        return result


class Runner(fixture.Runner):
    __module__=fixture.Runner.__module__
    def __init__(self,tp,engine):
        super().__init__(tp.world_size,engine)
        self.vllm_config.model_config.hf_text_config.hidden_size=2048
        self.layer=Layer(tp.world_size)
        self.model.set_submodule(a.OWNER.rsplit('.',1)[0],self.layer)
        self.owner=self.layer.self_attn
        modules={}
        d=a.destination
        r=a.replay
        for name in a.NAMES:
            modules.update({k:NS(sha=v) for k,v in a.sources(name).items()})
        modules['vllm.distributed.parallel_state']=NS(get_tp_group=lambda:tp)
        modules[d.AMD].Qwen4ExpDecoderLayer=Layer
        modules[d.HC].AscendTextGatedResidual=HC
        for mod in (d.HC,d.HC_IMPL):
            for name in d.COMBINE:
                setattr(modules[mod],name,combine_final)
        modules[QSA]=NS(AscendQSAImpl=Backend)
        modules[QSA].dispatch_qsa_attention=modules[r.DISPATCH].dispatch_qsa_attention=generic
        modules[QSA].qsa_gbsa_attention=modules[r.DISPATCH].qsa_gbsa_attention=modules[r.GBSA].qsa_gbsa_attention=generic
        for name in ('qsa_union_gbsa_attention','qsa_union_gbsa_attention_batch'):
            setattr(modules[r.DISPATCH],name,generic)
            setattr(modules[r.UNION],name,generic)
        modules[r.GBSA].generic_block_sparse_attention=modules[r.NATIVE].generic_block_sparse_attention=generic
        modules[r.GBSA].prepare_qsa_gbsa_inputs=modules[r.INPUTS].prepare_qsa_gbsa_inputs=generic
        self.loaded=modules

    def prepare_inputs(self,s):
        b=super().prepare_inputs(s)
        b.num_tokens_after_padding=b.num_tokens+b.num_tokens%2
        b.is_padding=torch.arange(b.num_tokens_after_padding)>=b.num_tokens
        return b

    def execute_model(self,s,dummy_run=False,is_profile=False):
        if dummy_run:
            return None
        self.prepare_inputs(s)
        if s.total_num_scheduled_tokens:
            for layer in getattr(self,'calls',[self.layer]):
                result=layer(torch.tensor(s.positions))
            return result


class Entry(common.Entry):
    def configure(self,c):
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-attention'))
        self.enterContext(patch.object(a,'runner_signature',lambda r,**kw:inspect.signature(r.execute_model)))
        self.enterContext(patch('fault_injection.b3.service_qsa_input._digest',lambda m:m.sha))
        def checked(owner,role,*,cache_evidence):
            cache_evidence['measured']={k:v for k,v in a.COMMON.items()}
            cache_evidence['measured'][QSA]='a'*64
            fields=fixture.reviewed(owner,role)
            return {k:v for k,v in fields.items() if k not in ('sources','qsa')}
        for handler in (a.replay,a.destination):
            self.enterContext(patch.object(handler,'dispatch',checked))
        if getattr(self,'full',False):
            kinds=(['linear_attention']*3+['indexed_attention'])*10
            c.review_axis(kinds)
        c.runners=[]
        c.inv=[]
        for x in c.ids:
            r=Runner(group(x['tp'],x['rank']),x['replica']['engine'])
            if getattr(self,'full',False):
                cfg=r.vllm_config.model_config.hf_text_config
                cfg.layer_types,cfg.num_hidden_layers=kinds,len(kinds)
                r.calls=[]
                layers=nn.ModuleList()
                for i,k in enumerate(kinds):
                    if k=='linear_attention':
                        layers.append(nn.Module())
                        continue
                    layer=Layer(len(x['tp']))
                    layer.self_attn.layer_name=f'runner.layer.{i}.self_attn'
                    layers.append(layer)
                    r.calls.append(layer)
                r.model.language_model.model.layers=layers
                r.layer=r.calls[0]
                r.owner=r.layer.self_attn
            x['runtime']=a.deployment(r)
            c.runners.append(r)
            with patch.dict(sys.modules,r.loaded):
                c.inv.append(a.Inventory(r,x))
                self.assertFalse(c.inv[-1].errors)
        return a.NAMES

    def local(self,rank,method,stage,data):
        w=self.hosts[rank]
        groups=w._dcat_service_identity['replica']
        loaded=w.model_runner.loaded
        state=loaded['vllm.distributed.parallel_state']
        for k in ('world','dp','ep'):
            setattr(state,'get_'+k+'_group',lambda axis=k:group(groups[axis],rank))
        with patch.dict(sys.modules,loaded):
            return common.wire(getattr(w,method)(stage,common.wire(data)))

    def replace_target(self):
        self.case.runners[2].layer.mlp_hyper_connection.combine=lambda x,y:x

    @torch.inference_mode()
    def drive(self,i,key,data):
        for index,r in enumerate(self.case.runners):
            with patch.dict(sys.modules,r.loaded):
                if index//2!=self.answers%2:
                    r.execute_model(fixture.batch(positions=()),dummy_run=True)
                    continue
                for pos in ([0,1,2],[3,4],[5],[6],[7]):
                    r.execute_model(fixture.batch(key,pos,31))
        return 5

    def test_receipt_refusal(self):
        for name in self.names:
            kwargs=self.variant(name)
            paired_text.execute_entry(self,**kwargs,program='dcat')
            prefix='dcat-'+kwargs['public'].split('.')[-1]
            tag=prefix+'-query-2'
            def refused(change):
                def tamper(file):
                    p=copy.deepcopy(self.doc(file))
                    if file==tag:
                        change(p['ranks'])
                    return p
                with self.assertRaises((ValueError,KeyError)):
                    paired_text.cycle(tamper,[self.view],self.files['permit-scope'],name,kwargs['public'],
                                      'dcat',self.case.owners)
            def last(ranks):
                return ranks[-1]['value']['report']['replica_axis']['steps'][-1]
            refused(lambda t:t.pop())
            refused(lambda t:t.reverse())
            refused(lambda t:last(t)['first'].__setitem__(0,77))
            refused(lambda t:last(t)['slots'].__setitem__(0,32))
            refused(lambda t:last(t)['extent'].update(padding=0))
            refused(lambda t:last(t)['receipt'].update(physical=1))
            if name==a.DESTINATION_NAME:
                refused(lambda t:last(t)['receipt'].update(untouched=0))
            else:
                refused(lambda t:last(t)['receipt'].update(projected=False))
                refused(lambda t:last(t)['parts'][0].update(sink_once=True))

    def test_per_engine_head_binding(self):
        name=a.DESTINATION_NAME
        rows=[s['sites'][name] for s in self.view['sites']]
        c=self.case
        a.verify_sites(rows,c.owners,c.ids,name)
        for field,value in [('group',list(c.rank)),('group',list(reversed(c.ids[2]['tp']))),
                            ('sources',{}),('unsharded_tokens',False)]:
            wrong=copy.deepcopy(rows)
            wrong[2]['dispatch'][field]=value
            wrong[2]['witness']=a._proof(c.ids[2],wrong[2])
            with self.assertRaises(ValueError):
                a.verify_sites(wrong,c.owners,c.ids,name)
        for missing in (rows[:-1],rows[::-1],rows[:3]+[rows[0]]):
            with self.assertRaises(ValueError):
                a.verify_sites(missing,c.owners,c.ids,name)

    def test_real_tp1_head_extent(self):
        c=self.case
        c.group(1)
        rows={name:[] for name in a.NAMES}
        for x in c.ids:
            r=Runner(group(x['tp'],x['rank']),x['replica']['engine'])
            x['runtime']=a.deployment(r)
            with patch.dict(sys.modules,r.loaded):
                inv=a.Inventory(r,x)
                self.assertFalse(inv.errors)
                for k,v in inv.discovery(a.NAMES).items():
                    rows[k].append(v)
        for name,records in rows.items():
            a.verify_sites(records,c.owners,c.ids,name)
        for r in rows[a.DESTINATION_NAME]:
            self.assertFalse(r['ownership']['complete'])
            self.assertEqual(r['ownership']['source_heads'],[0,8])
            self.assertEqual(r['ownership']['local_heads'],[0,16])

    def test_odd_batch_padding_and_gaps(self):
        from fault_injection.b3.service_q4_row_extent import row_extent
        for n in (1,2,3,4,5,31,32):
            count=n+n%2
            b=NS(num_tokens=n,num_tokens_after_padding=count,is_padding=torch.arange(count)>=n)
            self.assertEqual(row_extent(b,n,2),dict(physical=count,valid=n,padding=count-n))
            b.is_padding[0]=True
            with self.assertRaisesRegex(ValueError,'Q4_PHYSICAL_ROWS'):
                row_extent(b,n,2)
            b.is_padding=torch.arange(count)>=n
            if n!=count:
                b.is_padding[-1]=False
                with self.assertRaisesRegex(ValueError,'Q4_PHYSICAL_ROWS'):
                    row_extent(b,n,2)
            b.num_tokens_after_padding=count+2
            b.is_padding=torch.arange(count+2)>=n
            with self.assertRaisesRegex(ValueError,'Q4_PHYSICAL_ROWS'):
                row_extent(b,n,2)

    def test_inplace_gate_with_padding(self):
        lib=torch.library.Library('vllm','FRAGMENT')
        op='qwen4_exp_ascend_qsa_sigmoid_mul_'
        lib.define(op+'(Tensor(a!) x, Tensor gate, int count) -> ()')
        self.addCleanup(lib._destroy)
        def hot(x,gate,count):
            self.assertEqual(x.shape,gate.shape)
            self.assertEqual(len(x),count)
            self.assertEqual(count%2,0)
            self.assertFalse(x[-1].count_nonzero() if count>2 else False)
            x.mul_(gate.sigmoid())
        lib.impl(op,hot,'CPU')
        for r in self.case.runners:
            r.owner.hot=True
        result=paired_text.execute_entry(self,**self.variant(a.MASS_NAME),program='dcat')
        self.assertTrue(result['triggered'] and result['state_restored'])
        shards=[s for w in result['waves'] for g in w['groups'] for s in g['shards'] if s['valid_rows']]
        self.assertTrue(shards)
        self.assertTrue(all(s['physical_rows']>s['valid_rows'] and
                            set(s['readers'])=={'vllm::'+op} for s in shards))

    def test_late_owner_change_and_cross_group(self):
        name=a.DESTINATION_NAME
        kwargs=self.variant(name)
        paired_text.execute_entry(self,**kwargs,program='dcat')
        tag='dcat-'+kwargs['public'].split('.')[-1]+'-query-2'
        actual=self.doc(tag)
        view=copy.deepcopy(actual)
        view['ranks'][-1]['boot']='a'*32
        with self.assertRaises(ValueError):
            paired_text.cycle(lambda k:view if k==tag else self.doc(k),[self.view],self.doc('permit-scope'),
                              name,kwargs['public'],'dcat',self.case.owners)
        ranks=actual['ranks']
        values={r['rank']:copy.deepcopy(r['value']['report']) for r in ranks}
        teams=self.case.owners.tp
        records={str(r['rank']):r['sites'][name] for r in self.view['sites']}
        src=values[teams[0][0]]['replica_axis']['steps'][0]['requests'][0]
        for rank in teams[1]:
            steps=values[rank]['replica_axis']['steps']
            key=steps[0]['requests'][0]
            for s in steps:
                s['requests']=[src if k==key else k for k in s['requests']]
        with self.assertRaisesRegex(ValueError,'PAIRED_ATTENTION_DP'):
            paired_text._wave(self.case.owners,self.case.ids,name,values,None,records)

class AllLayers(unittest.TestCase):
    def test_logical_key_extent_never_signs_kernel_replay(self):
        from tools.service_validation.paired_attention import proxy_samples
        basic=dict(group=4,first_keys=[0,1,2,3])
        samples=[dict(parts=[dict(basic,keys=128),dict(basic,keys=129,first_keys=[0,2,7,8]),
                             dict(basic,keys=512,skip='NO_REPLAY_DELTA')])]
        r=proxy_samples(a.MASS_NAME,samples)
        self.assertEqual([r[k] for k in ('min_visible_keys','max_visible_keys','above_128_visible',
                                         'noninitial_prefix','retained_rows')],[128,129,1,1,2])
        self.assertFalse(r['physical_tile_crossing_proven'] or r['kernel_replay_proven'])
        self.assertIsNone(proxy_samples(a.MASS_NAME,[])['max_visible_keys'])

    def setup_entry(self):
        entry=Entry('test_entries')
        entry.full=True
        self.addCleanup(entry.doCleanups)
        entry.setUp()
        return entry

    def test_all_points_both_entries_and_undo(self):
        entry=self.setup_entry()
        for name in entry.names:
            kwargs=entry.variant(name)
            for program in ('dcat','dcatpfi-registry'):
                result=paired_text.execute_entry(entry,**kwargs,program=program)
                self.assertTrue(result['state_restored'] and result['all_sites_read'])
                self.assertEqual([len(m['reads']) for m in result['layer_coverage']],[10]*4)
                proxies=[s['proxy'] for w in result['waves'] for g in w['groups']
                         for row in g['shards_by_site'] for s in row]
                if name==a.DESTINATION_NAME:
                    self.assertTrue(any(p['retained_calls'] for p in proxies))
                    self.assertFalse(any(p['producer_redirection_proven'] or p['kernel_address_error_proven']
                                         for p in proxies))
                else:
                    self.assertTrue(any(p['retained_rows'] for p in proxies))
                    self.assertFalse(any(p['physical_tile_crossing_proven'] or p['kernel_replay_proven']
                                         for p in proxies))
                for r in entry.case.runners:
                    self.assertNotIn('execute_model',vars(r))
                    for l in r.calls:
                        self.assertNotIn('_dispatch_qsa',vars(l.self_attn.impl))
                        self.assertNotIn('forward',vars(l.self_attn.o_proj))
                    self.assertIs(r.loaded[a.replay.GBSA].generic_block_sparse_attention,generic)
                    self.assertIs(r.loaded[a.destination.HC].combine_final,combine_final)
            tag='dcat-'+kwargs['public'].split('.')[-1]+'-query-2'
            for mode in ('order','skip','site','reader'):
                def tamper(file):
                    data=copy.deepcopy(entry.doc(file))
                    if file==tag:
                        report=data['ranks'][-1]['value']['report']
                        values=report['replica_axis']['steps'][-1]['receipt']
                        if mode=='order':
                            values.reverse()
                        elif mode=='skip':
                            values.pop()
                        elif mode=='site':
                            report['points'][-1]['site']=report['points'][0]['site']
                        else:
                            values[-1]['reader']='unreviewed'
                    return data
                with self.assertRaises(ValueError):
                    paired_text.cycle(tamper,[entry.view],entry.files['permit-scope'],name,
                                      kwargs['public'],'dcat',entry.case.owners)

    @torch.inference_mode()
    def test_declared_handoff_odd_padding_and_release(self):
        from fault_injection.b3.service_text_plan import TextSession
        from fault_injection.b3.service_worker import Binding
        case=self.setup_entry().case
        os.environ.pop('DCAT_DEDICATED_TASK')
        for r,inv in zip(case.runners,case.inv,strict=True):
            with patch.dict(sys.modules,r.loaded):
                prior=None
                for generation,name in enumerate((*a.NAMES,a.DESTINATION_NAME),1):
                    rec,target,adapter=inv.target(name)
                    binding=Binding(r,target,adapter,inv,role=a.CONTRACTS[name].role)
                    binding.site=rec['site']
                    tx=TextSession.select(name,binding)
                    if prior:
                        prior.transfer_idle(tx,generation)
                    stamp=dict(service=case.owners.service,owner='dcat-'+'b'*32,
                               generation=generation,action='enable')
                    tx.worker_step('drained',stamp,name,operation='on')
                    self.assertIsNone(binding.live)
                    tx.worker_step('applied',stamp,name,operation='on')
                    self.assertEqual(set(inv.writers[name]),{(id(obj),k) for obj,k,*_ in binding.live.pins})
                    r.execute_model(fixture.batch(positions=()),dummy_run=True)
                    r.execute_model(fixture.batch('real',[0,1,2],31))
                    first=tx.worker_status()
                    self.assertIsNone(first['first_failure'])
                    if name==a.MASS_NAME:
                        # Three valid keys and one padding row cannot form a
                        # complete four-key group. Exercise a real next group.
                        self.assertEqual(first['readers'],0)
                        r.execute_model(fixture.batch('real',[3,4,5],31))
                    status=tx.worker_status()
                    self.assertIsNone(status['first_failure'])
                    self.assertEqual(len(status['points']),10)
                    self.assertTrue(all(p['readers'] for p in status['points']))
                    self.assertEqual(status['replica_axis']['steps'][-1]['extent'],
                                     dict(physical=4,valid=3,padding=1))
                    off=dict(stamp,action='disable')
                    tx.worker_step('drained',off,name,operation='off')
                    tx.worker_step('applied',off,name,operation='off')
                    self.assertTrue(tx.audit()['bytes_verified'])
                    self.assertNotIn('execute_model',vars(r))
                    prior=tx

    def test_axis_and_alias_boundaries(self):
        entry=self.setup_entry()
        c=entry.case
        r=c.runners[0]
        with patch.dict(sys.modules,r.loaded):
            cfg=r.vllm_config.model_config.hf_text_config
            cfg.layer_types[0],cfg.layer_types[3]=cfg.layer_types[3],cfg.layer_types[0]
            for name in entry.names:
                with self.assertRaises(ValueError):
                    c.inv[0].target(name)
            cfg.layer_types[0],cfg.layer_types[3]=cfg.layer_types[3],cfg.layer_types[0]
            r.calls[-1].self_attn.o_proj=r.calls[0].self_attn.o_proj
            replacement=a.Inventory(r,c.ids[0])
            self.assertIn(a.MASS_NAME,replacement.errors)
            self.assertIn(a.DESTINATION_NAME,replacement.records)
