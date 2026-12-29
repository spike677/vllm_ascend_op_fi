"""Two busy/idle DP domains with unequal local peaks. No simulated Native qualification."""
import copy
import inspect
import json
import os
import unittest
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn

from fault_injection.b3 import service_tp_replica as tp, service_tp_site as site
from fault_injection.b3 import service_tp_sum as product, service_tp_receipt as receipt
from fault_injection.b3.service_tp_operand import ballot, decide, prepare
from fault_injection.b3.service_tp_trace import sample
from fault_injection.b3.service_qsa_input import PATHS
from fault_injection.engines.collective_quant_error import quantize_dequantize
from tools.service_validation import paired_text, paired_tp
import test_attention_execution as axis
import test_text_execution as common
import test_text_replica as fixture


def operand(n,i):
    # All physical rows are sent, including a suffix which can set the scale.
    x=torch.arange((n+n%2)*2048).reshape(-1,2048).remainder(253).bfloat16()
    x[0,0]=-(384. if i else 641.)
    if n%2:
        x[n:,1]=(-1024. if i else 257.)
    return x


def reduction(tensor,op=dist.ReduceOp.SUM,group=None,async_op=False):
    other=operand(group.n,1-group.i)
    if group.active:
        other=quantize_dequantize(other)[0]
    tensor.add_(other)
    group.calls+=1


class NPUCommunicator:
    quantized_ar=None
    def all_reduce(self,input_):
        dist.all_reduce(input_,group=self.device_group)
        return input_


class Team(NS):
    def all_reduce(self,input_):
        return self.device_communicator.all_reduce(input_)


class Linear(nn.Module):
    input_is_parallel=reduce_results=True
    quant_method=NS()
    custom_op=bias=None
    input_size=output_size=2048

    def __init__(self,g):
        super().__init__()
        self.tp_rank=g.rank_in_group
        self.tp_size=g.world_size
        self.input_size_per_partition=self.input_size//self.tp_size
        self.tp=g

    def forward(self,input_):
        n=input_
        g=self.tp.device_group
        g.n=n
        x=operand(n,self.tp_rank)
        out=self.tp.all_reduce(x)
        if g.active:
            assert torch.equal(x,operand(n,self.tp_rank))
        return out


class Projection(nn.Module):
    def __init__(self,g):
        super().__init__()
        self.impl=NS()
        self.o_proj=Linear(g)

    def forward(self,positions,hidden_states=None):
        return self.o_proj(positions)


class HC(nn.Module):
    def combine_and_mix(self,prev_block_output):
        return prev_block_output+1


class Runner(axis.Runner):
    __module__=fixture.Runner.__module__
    def __init__(self,g,engine):
        super().__init__(g,engine)
        self.layer.self_attn=Projection(g)
        self.layer.mlp_hyper_connection=HC()

    def execute_model(self,s,dummy_run=False,is_profile=False):
        if dummy_run:
            return
        self.prepare_inputs(s)
        for layer in getattr(self,'calls',[self.layer]):
            result=layer.mlp_hyper_connection.combine_and_mix(layer.self_attn(len(s.positions)))
        return result


class Scoped(receipt.SumReceipt):
    """Share one CPython interpreter among four otherwise independent runners."""
    def start(self):
        self.slot=-1

    def stop(self):
        self.slot=None

    def bound(self):
        return self.slot==-1

    def invoke(self,*a,**kw):
        self.slot=None
        super().start()
        try:
            return super().invoke(*a,**kw)
        finally:
            super().stop()
            self.slot=-1


def votes(src,g,key,step,rows,width,eligible,**kw):
    return decide(src,g,key,step,rows,width,eligible,exchange=lambda group,raw:[
        raw if r==g.rank else ballot(g.ranks,r,key,step,src.shape,True) for r in g.ranks],**kw)


class Entry(common.Entry):
    local=axis.Entry.local

    def configure(self,c):
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-dp-sum'))
        self.enterContext(patch.object(tp,'runner_signature',lambda r,**kw:inspect.signature(r.execute_model)))
        self.enterContext(patch.object(product,'SumReceipt',Scoped))
        self.enterContext(patch.object(product,'decide',votes))
        self.enterContext(patch.object(receipt,'sample',lambda *a:dict(sample(*a),stream=901)))
        self.enterContext(patch.object(dist,'all_reduce',reduction))
        base=type('Base',(),dict(all_reduce=lambda self,input_:input_))
        hashes=site.expected_sources('q4',list(PATHS)[-1])
        sources={reduction:site.DIST,Team.all_reduce:hashes['group'],Linear.forward:hashes['linear'],
                 Projection.forward:hashes['projection'],base.all_reduce:hashes['base'],
                 NPUCommunicator.all_reduce:hashes['transport'],HC.combine_and_mix:hashes['reader']}
        self.enterContext(patch.object(site,'source',lambda f:sources[getattr(f,'__func__',f)]))
        self.enterContext(patch.object(dist,'get_backend',lambda g:g.backend))
        self.enterContext(patch.object(dist,'get_process_group_ranks',lambda g:g.members))
        c.runners=[]
        c.inv=[]
        if getattr(self,'full',False):
            kinds=(['linear_attention']*3+['indexed_attention'])*10
            c.review_axis(kinds)
        for x in c.ids:
            g=Team(**vars(axis.group(x['tp'],x['rank'])))
            g.cpu_group=NS(backend='gloo',members=list(x['tp']))
            g.device_group=NS(backend='hccl',members=list(x['tp']),i=g.rank_in_group,calls=0,active=False)
            g.device_communicator=NPUCommunicator()
            g.device_communicator.device_group=g.device_group
            g.unique_name='tp:0'
            g.use_custom_op_call=True
            r=Runner(g,x['replica']['engine'])
            r.loaded['vllm.distributed.device_communicators.base_device_communicator']=NS(DeviceCommunicatorBase=base)
            if getattr(self,'full',False):
                cfg=r.vllm_config.model_config.hf_text_config
                cfg.layer_types,cfg.num_hidden_layers=kinds,len(kinds)
                r.calls=[]
                layers=nn.ModuleList()
                for i,k in enumerate(kinds):
                    if k=='linear_attention':
                        layers.append(nn.Module())
                        continue
                    layer=axis.Layer(len(x['tp']))
                    layer.layer_idx=i
                    layer.self_attn=Projection(g)
                    layer.mlp_hyper_connection=HC()
                    layers.append(layer)
                    r.calls.append(layer)
                r.model.language_model.model.layers=layers
                r.layer=r.calls[0]
            x['runtime']=tp.deployment(r)
            c.runners.append(r)
            with patch.dict(sys.modules,r.loaded),patch.object(dist,'get_rank',return_value=x['rank']):
                c.inv.append(tp.Inventory(r,x))
                self.assertFalse(c.inv[-1].errors)
        return tp.NAMES

    def replace_target(self):
        self.case.runners[-1].layer.self_attn.o_proj.tp.device_communicator.quantized_ar=object()

    @torch.inference_mode()
    def drive(self,i,key,data):
        for rank,r,x in zip(self.case.rank,self.case.runners,self.case.ids,strict=True):
            g=r.layer.self_attn.o_proj.tp
            device=g.device_group
            device.active=getattr(getattr(self.hosts[rank],'_dcat_binding',None),'live',None) is not None
            start=device.calls
            with patch.dict(sys.modules,r.loaded):
                busy=x['replica']['engine']==self.answers%len(self.groups)
                if busy:
                    for pos in ([0,1,2],[3,4],[5],[6],[7]):
                        r.execute_model(fixture.batch(key,pos,31))
                else:
                    r.execute_model(fixture.batch(positions=()),dummy_run=True)
            self.assertEqual(device.calls-start,5*len(getattr(r,"calls",[r.layer])) if busy else 0)
        return 5

    def test_corrupt_query(self):
        k=self.variant(tp.TP_NAME)
        paired_text.execute_entry(self,**k,program='dcat')
        tag='dcat-'+k['public'].split('.')[-1]+'-query-2'
        rows=self.files[tag]['ranks']
        reports={w['rank']:w['value']['report'] for w in rows}
        sites={str(w['rank']):w['sites'][tp.TP_NAME] for w in self.view['sites']}
        def verify(p):
            return paired_tp.summarize(self.case.owners,self.case.ids,tp.TP_NAME,p,None,sites)
        accepted=verify(reports)
        wrong=copy.deepcopy(reports)
        wrong[self.case.rank[-1]]['replica_axis']['steps'][0]['counts'][0]+=4096
        with self.assertRaisesRegex(ValueError,'SAMPLE_STEP_BUDGET'):
            verify(wrong)
        self.assertTrue(all(g['framework_sum'] and not g['native_proven'] for g in accepted))
        for group in accepted:
            self.assertEqual(group['members'],list(self.case.owners.tp[group['engine']]))
            self.assertTrue(any(s['padding_drives_scale'] for s in group['shards']))
        for change in (
                lambda r:r.update(group=r['group'][::-1]),
                lambda r:r.update(rank_index=0),
                lambda r:r['replica_axis']['steps'][0]['slots'].__setitem__(0,32),
                lambda r:r['replica_axis']['steps'][0]['extent'].update(padding=0),
                lambda r:r['receipts'][0].update(reader=0),
                lambda r:r['receipts'][0]['source_sample']['padding_peak'].update(word=0),
                lambda r:r['receipts'][0]['source_sample']['words'].__setitem__(0,0),
                lambda r:r['receipts'][0]['source_sample'].update(valid_changed=0),
                lambda r:r['receipts'][0].update(scale_bits='3f800000'),
                lambda r:r['receipts'][0]['received'].update(sha256='e'*64),
                lambda r:r.update(native_proven=True)):
            p=copy.deepcopy(reports)
            change(p[self.case.owners.tp[-1][-1]])
            with self.assertRaises(ValueError):
                verify(p)
        with self.assertRaises(ValueError):
            verify(dict(list(reports.items())[:-1]))

    def test_sites_and_epoch(self):
        c=self.case
        rows=[s['sites'][tp.TP_NAME] for s in self.view['sites']]
        self.assertTrue(tp.verify_sites(rows,c.owners,c.ids,tp.TP_NAME))
        for mutate in (lambda a:a.update(boot='c'*32),
                       lambda a:a['ownership'].update(input_columns=[0,1]),
                       lambda a:a['dispatch'].update(group=c.ids[0]['ep']),
                       lambda a:a['dispatch']['methods'].update(projection='f'*64)):
            wrong=copy.deepcopy(rows)
            mutate(wrong[-1])
            with self.assertRaises(ValueError):
                tp.verify_sites(wrong,c.owners,c.ids,tp.TP_NAME)
        self.replace_target()
        with patch.dict(sys.modules,c.runners[-1].loaded):
            with self.assertRaisesRegex(ValueError,'TP_QUANTIZED_DISPATCH_UNPROVEN'):
                c.inv[-1].target(tp.TP_NAME)

    def test_distinct_scale_and_padding_only(self):
        for n in (1,2,3,5,31,32):
            for i in range(2):
                src=operand(n,i)
                rows,width=src.shape
                info=prepare(src,rows,width,valid_rows=n)
                raw=info.source_sample
                event=dict(source_sample=raw,send=sample(info.tensor),
                           changed=info.changed,scale_bits=info.step_fp32)
                ext=dict(valid=n,physical=rows,padding=rows-n)
                self.assertEqual(paired_tp.source_reference(event,ext,width),bool(n%2 and i))
        x=torch.zeros(2,2048,dtype=torch.bfloat16)
        x[1,:2]=torch.tensor([257.,1.])
        run=prepare(x,2,2048,valid_rows=1)
        self.assertTrue(run.changed>0 and run.source_sample['valid_changed']==0)
        for n in (0,True,3):
            with self.assertRaisesRegex(ValueError,'TP_VALID_PREFIX'):
                prepare(x,2,2048,valid_rows=n)

    def test_source_evidence_and_interface(self):
        r,x=self.case.runners[0],self.case.ids[0]
        with patch.dict(sys.modules,r.loaded), patch.object(dist,'get_rank',return_value=x['rank']), \
                patch.object(site,'source',return_value='f'*64):
            changed=tp.Inventory(r,x)
            self.assertFalse(changed.errors)
            self.assertIn('tp.projection',changed.runner_evidence['unverified'])
            with patch.object(HC,'combine_and_mix',lambda self,wrong:wrong):
                self.assertIn('TP_READER_INTERFACE',tp.Inventory(r,x).errors[tp.TP_NAME])

    def test_mixed_step_real_schedule(self):
        # Feed a mixed prefilling/decoding frame into the actual bound Worker.
        k=self.variant(tp.TP_NAME)
        self.command('opened',['dcat','inject',k['public']])
        self.assertEqual(self.files['opened-command']['exit'],0)
        try:
            c=self.case
            for r,x in zip(c.runners,c.ids,strict=True):
                engine=x['replica']['engine']
                with patch.dict(sys.modules,r.loaded):
                    if engine:
                        r.execute_model(fixture.batch(positions=()),dummy_run=True)
                        continue
                    batch=fixture.batch('prefill',range(31),30)
                    batch.num_scheduled_tokens=dict(prefill=30,decode=1)
                    r.layer.self_attn.o_proj.tp.device_group.active=True
                    r.execute_model(batch)
            query=self.request('status',{})
            reports={w['rank']:w['value']['report'] for w in query['ranks']}
            sites={str(w['rank']):w['sites'][tp.TP_NAME] for w in self.view['sites']}
            groups=paired_tp.summarize(c.owners,c.ids,tp.TP_NAME,reports,None,sites)
            self.assertEqual([g['scheduled'] for g in groups],[[1,30],[]])
            self.assertTrue(all(s['physical_rows']==32 for s in groups[0]['shards']))
            self.assertFalse(groups[1]['changed_and_read'])
        finally:
            self.command('closed',['dcat','clean',k['public']])
            self.assertEqual(self.files['closed-command']['exit'],0)

class FullScope(unittest.TestCase):
    def setup_entry(self):
        entry=Entry('test_entries')
        entry.full=True
        self.addCleanup(entry.doCleanups)
        entry.setUp()
        return entry

    def test_both_entries_and_receipt_ownership(self):
        entry=self.setup_entry()
        kw=entry.variant(tp.TP_NAME)
        for program in ('dcat','dcatpfi-registry'):
            result=paired_text.execute_entry(entry,**kw,program=program)
            self.assertTrue(result['state_restored'] and result['all_sites_read'])
            self.assertTrue(result['full_replay'] and result['schedule_complete'])
            self.assertTrue(result['both_groups_consumed'])
            self.assertFalse(result['native_proven'])
            self.assertEqual([len(m['reads']) for m in result['layer_coverage']],[10]*4)
            for r in entry.case.runners:
                self.assertNotIn('execute_model',vars(r))
                self.assertNotIn('all_reduce',vars(r.layer.self_attn.o_proj.tp.device_communicator))
                for layer in r.calls:
                    self.assertNotIn('forward',vars(layer.self_attn.o_proj))
                    self.assertNotIn('combine_and_mix',vars(layer.mlp_hyper_connection))
        tag='dcat-'+kw['public'].split('.')[-1]+'-query-2'
        reports={w['rank']:w['value']['report'] for w in entry.files[tag]['ranks']}
        sites={str(w['rank']):w['sites'][tp.TP_NAME] for w in entry.view['sites']}
        for change in (lambda v:v['points'].pop(),
                       lambda v:v['points'][0].update(site=v['points'][1]['site']),
                       lambda v:v['replica_axis']['steps'][0]['receipt'].reverse(),
                       lambda v:v['points'][0]['receipts'][0].update(request=v['points'][1]['receipts'][0]['request']),
                       lambda v:v.update(sums=0)):
            wrong=copy.deepcopy(reports)
            change(wrong[entry.case.rank[-1]])
            with self.assertRaises(ValueError):
                paired_tp.summarize(entry.case.owners,entry.case.ids,tp.TP_NAME,wrong,None,sites)


    @torch.inference_mode()
    def test_declared_session_includes_actual_tp_communicator_only(self):
        from fault_injection.b3.service_worker import Binding
        from fault_injection.b3.service_text_plan import TextSession
        c=self.setup_entry().case
        os.environ.pop('DCAT_DEDICATED_TASK')
        for r,inv in zip(c.runners,c.inv,strict=True):
            with patch.dict(sys.modules,r.loaded):
                name=tp.TP_NAME
                rec,items,cls=inv.target(name)
                b=Binding(r,items,cls,inv,role=tp.CONTRACTS[name].role)
                b.site=rec['site']
                tx=TextSession.select(name,b)
                stamp=dict(service=c.owners.service,owner='dcat-'+'c'*32,
                           generation=1,action='enable')
                g=r.layer.self_attn.o_proj.tp
                self.assertEqual(tuple(g.ranks),c.owners.tp[inv.identity['replica']['engine']])
                self.assertEqual([(obj,key) for obj,key in inv.writers[name] if key=='all_reduce'],
                                 [(id(g.device_communicator),'all_reduce')])
                tx.worker_step('drained',stamp,name,operation='start')
                tx.worker_step('applied',stamp,name,operation='start')
                g.device_group.active=True
                r.execute_model(fixture.batch(positions=()),dummy_run=True)
                self.assertEqual(g.device_group.calls,0)
                r.execute_model(fixture.batch('prefill',[0,1,2],31))
                status=tx.worker_status()
                self.assertIsNone(status['first_failure'])
                self.assertEqual(status['sums'],len(r.calls))
                self.assertEqual(len(r.calls),g.device_group.calls)
                self.assertEqual(status['readers'],status['sums'])
                self.assertFalse(status['native_proven'])
                self.assertEqual(status['replica_axis']['steps'][0]['extent'],
                                 dict(valid=3,physical=4,padding=1))
                for phase in ('drained','applied'):
                    tx.worker_step(phase,dict(stamp,action='disable'),name,operation='stop')
                g.device_group.active=False
                self.assertTrue(tx.audit()['idle_audit'])
                self.assertNotIn('all_reduce',vars(g.device_communicator))
                self.assertNotIn('execute_model',vars(r))

    def test_partial_install_rolls_back(self):
        entry=self.setup_entry()
        entry.test_rank_refuses_after_prepare()
        for r in entry.case.runners:
            self.assertNotIn('all_reduce',vars(r.layer.self_attn.o_proj.tp.device_communicator))
            for layer in r.calls:
                self.assertNotIn('forward',vars(layer.self_attn.o_proj))

    @torch.inference_mode()
    def test_after_sampling(self):
        from dcatpfi_tools.service_socket import MAX_RESPONSE
        entry=self.setup_entry()
        name=entry.variant(tp.TP_NAME)['public']
        entry.command('begin',['dcat','inject',name])
        self.assertEqual(entry.files['begin-command']['exit'],0)
        case=entry.case
        sites={str(w['rank']):w['sites'][tp.TP_NAME] for w in entry.view['sites']}
        def verify(rows,old=None,ids=None):
            return paired_tp.summarize(case.owners,ids or case.ids,tp.TP_NAME,rows,old,sites)
        def wave(tag,count,both=True):
            for runner,x in zip(case.runners,case.ids,strict=True):
                with patch.dict(sys.modules,runner.loaded):
                    runner.layer.self_attn.o_proj.tp.device_group.active=True
                    engine=x['replica']['engine']
                    if not both and engine:
                        runner.execute_model(fixture.batch(positions=()),dummy_run=True)
                        continue
                    for i in range(count):
                        runner.execute_model(fixture.batch(f'{tag}-{engine}',range(i,i+1),31))
            entry.command(tag,['dcat','query',name])
            self.assertEqual(entry.files[tag+'-command']['exit'],0)
            return {w['rank']:w['value']['report'] for w in entry.files[tag]['ranks']}
        previous=None
        for tag,n,step in [('first',32,32),('second',1,33),('live',1,34)]:
            rows=wave(tag,n)
            groups=verify(rows,previous)
            for g in groups:
                self.assertEqual(g['full_replay'],step==32)
                self.assertEqual(g['detail_omitted'],int(step>32))
                self.assertEqual((g['completed_total'],g['retained_total'],g['omitted_total']),
                                 (step,32,step-32))
                self.assertEqual(g['scheduled'],[n])
                self.assertTrue(g['changed_and_read'])
                self.assertEqual(g['reads_by_shard_and_site'],[[n]*10]*2)
                self.assertEqual(list(map(len,g['framework_sum_by_site'])),[32 if step==32 else 0]*10)
            previous=rows
        for worker in entry.request('status',{})['ranks']:
            report=worker['value']['report']
            self.assertIsNone(report['first_failure'])
            self.assertEqual(report['readers'],340)
            for layer in report['points']:
                self.assertEqual((layer['readers'],len(layer['receipts']),layer['detail_omitted']),(34,32,2))
                self.assertEqual(layer['attempts']['hits'],34)
        rank=case.rank[-1]
        with self.assertRaises(ValueError):
            verify({r:v for r,v in rows.items() if r!=rank})
        with self.assertRaises(ValueError):
            verify(rows,ids=[dict(case.ids[0],boot='0'*32),*case.ids[1:]])
        for change in (lambda v:v['points'][0].update(detail_omitted=1),
                       lambda v:v['points'][0]['receipts'].pop(),
                       lambda v:v['replica_axis']['steps'].reverse(),
                       lambda v:v['replica_axis']['steps'][-1]['receipt'][0].update(result='e'*64),
                       lambda v:v['replica_axis']['steps'][-1]['receipt'][0].update(step=33),
                       lambda v:v['points'][0].update(digest='a'*64),
                       lambda v:v.update(readers=339)):
            wrong=copy.deepcopy(rows)
            change(wrong[rank])
            with self.assertRaises(ValueError):
                verify(wrong)
        for tag,n,extra in [('one',2,0),('two',62,2)]:
            more=wave(tag,n,False)
            first,idle=verify(more,previous)
            self.assertEqual(first['schedule_omitted'],extra)
            self.assertEqual(first['reads_by_shard_and_site'],[[n]*10]*2)
            self.assertTrue(first['changed_and_read'])
            self.assertFalse(idle['changed_and_read'])
            self.assertEqual(first['completed'],n)
            self.assertFalse(first['full_replay'])
            self.assertFalse(any(first['framework_sum_by_site']))
            previous=more
        entry.command('end',['dcat','clean',name])
        self.assertEqual(entry.files['end-command']['exit'],0)
        proof=entry.files['end']['evidence']
        key=proof['prepared_workers'][0]['binding']
        paired_text.shutdown_reports(previous,proof,sites,key)
        bad=copy.deepcopy(proof)
        bad['applied'][-1]['final']['readers']-=1
        with self.assertRaises(ValueError):
            paired_text.shutdown_reports(previous,bad,sites,key)
        for stage in ('live','end'):
            self.assertLess(len(json.dumps(entry.files[stage],separators=(',',':')))+1,MAX_RESPONSE)
