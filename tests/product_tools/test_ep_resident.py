"""Installed W4 restart policy, ordered TP pairs, no physical cards."""
import asyncio
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import test_expert_slots as slots
from test_ep_column_call import Replay
# Load before any patch.dict(sys.modules) fixture. Restoring a snapshot
# without this module can leave a stale package attribute from another test.
from dcatpfi_tools import service_ep_column_call as calls
from dcatpfi_tools.service_ep_commit import ColumnCommit
from dcatpfi_tools import service_ep_resident as ep
from dcatpfi_tools.service_replica_target import ExpertWriteGroup
from dcatpfi_tools.service_transition_evidence import Transition


def wire(value):
    return json.loads(json.dumps(value,allow_nan=False))


class ResidentCases(unittest.TestCase):
    def setUp(self):
        case=slots.ExpertScaleReview('test_ep4_gather_tensor_receipts')
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.column_env()
        self.view=view=asyncio.run(slots.startup(2))
        self.parts=[]
        self.blocks=[]
        self.rows=view['sites']
        from dcatpfi_tools.service_dedicated_gate import ANOMALY,ENTRY
        from fault_injection.b3.service_admission import deployment
        ingress=dict(cli=[ANOMALY,ENTRY],outer_to_inner=[ENTRY,ANOMALY])
        self.expected=dict(ingress=ingress,port=view['frontend']['port'],capacity=32,
                           max_model_len=1048576,max_batched_tokens=4096,asynchronous=True)
        view.update(dedicated=True,dedicated_ingress=dict(ingress,runtime_checked=True))
        make_column=slots.column_fixture
        def paired(runner,identity,experts):
            r=make_column(runner,identity,experts)
            r.vllm_config.model_config.max_model_len=self.expected['max_model_len']
            r.vllm_config.scheduler_config.max_num_batched_tokens=self.expected['max_batched_tokens']
            identity['runtime']=deployment(r)
            identity['software']['sha256']='b'*64
            return r
        self.enterContext(patch.object(slots,'column_fixture',paired))
        def initialize(owner,experts):
            # One deterministic model source for a subsequent independent boot.
            # torch.empty bias and offset buffers would contain arbitrary bytes.
            for layer,m in enumerate(experts):
                for role in ('w13','w2'):
                    getattr(m,role+'_scale_bias').fill_(layer+1+owner/4)
                    getattr(m,role+'_weight_offset').zero_()
        for i,row in enumerate(self.rows):
            (cache,runner,identity,boot),_,blocks=slots.owner_fixture(
                2,i,view=view,sp=False,columns=True,initialize=initialize)
            self.parts.append((cache,runner,identity,sys.modules['torch_npu'],row['projection_inventory']))
            self.blocks.append(blocks)
        self.select(ep.SCALE_NAME)
        self.ranks=tuple(r['rank'] for r in self.rows)
        self.boots={str(r['rank']):r['boot'] for r in self.rows}
        self.ctx=Transition(self.census['run'],3,'dcat-'+'e'*32,self.ranks,True,True,False,'enable')
        self.op='first'
        self.file=Path(self.enterContext(TemporaryDirectory())).resolve()/'permit.json'
        self.enterContext(patch.dict(os.environ,DCAT_SERVICE_TRIAL_FILE=str(self.file)))
        self.addCleanup(lambda:self.file.chmod(0o600) if self.file.exists() else None)

    def select(self,name):
        self.owners=[ep.Resident(*args,names=(name,)) for args in self.parts]
        for row,worker in zip(self.rows,self.owners,strict=True):
            row['sites']=worker.sites((name,))
        self.census=slots.merge_views([self.view])

    def grant(self,name):
        import hashlib
        if name not in self.owners[0].records:
            self.select(name)
        proof=ep.review_sites(self.census,self.view['identity'],self.rows,name)
        witnesses={r:t['witness'] for r,t in proof['discovery'].items()}
        record=dict(boots=self.boots,expires=int(time.time())+1440,
                    scope='isolated-development',targets={name:witnesses})
        self.file.write_text(json.dumps(record),encoding='utf-8')
        self.file.chmod(0o400)
        return dict(site=proof['site'],witnesses=witnesses,boots=self.boots,
                    permit=hashlib.sha256(self.file.read_bytes()).hexdigest())

    def test_read_only_rejects_other_variant_or_stale_permission(self):
        scale=self.owners[0]
        data=self.grant(ep.W4_CODE)
        first,second=self.owners[:2]
        self.assertNotEqual(first.records[ep.W4_CODE]['witness'],scale.records[ep.SCALE_NAME]['witness'])
        self.assertRaisesRegex(ValueError,'EP_RESIDENT_NAMES',first.sites,(ep.SCALE_NAME,))
        self.assertRaisesRegex(ValueError,'EP_RESIDENT_VARIANT',ep.Resident,*self.parts[0],names=ep.NAMES)
        self.assertEqual(first.records[ep.W4_CODE]['dispatch']['primitive']['encoding_bits'],4)
        with self.assertRaisesRegex(ValueError,'EP_RESIDENT_GRANT'):
            scale.enable('proposal',self.ctx,ep.SCALE_NAME,self.op,data)
        self.assertFalse(first.reader)
        self.file.chmod(0o600)
        self.file.unlink()
        with self.assertRaisesRegex(ValueError,'SERVICE_READ_ONLY'):
            second.enable('proposal',self.ctx,ep.W4_CODE,self.op,data)
        self.assertTrue(all(not worker.binding and not worker.reader for worker in self.owners))

    def test_no_default_grant_no_topology_fallback(self):
        from dcatpfi_tools.service_dedicated_worker import scope
        with patch.dict(os.environ,DCAT_DEDICATED_TASK='q4-ep-resident-scales',
                        DCAT_DEDICATED_DP='isolated-q4-2x2',DCAT_DEDICATED_RECOVERY=''):
            self.assertRaisesRegex(ValueError,'EP_RESTART_DECLARATION_REQUIRED',scope)
            os.environ['DCAT_DEDICATED_RECOVERY']=ep.POLICY
            self.assertEqual(scope(),(ep.SCALE_NAME,))
            for layout in ('isolated-q4-2x1','isolated-q4-1x2','isolated-v41-2x8'):
                os.environ['DCAT_DEDICATED_DP']=layout
                self.assertRaisesRegex(ValueError,'EP_RESTART_DECLARATION_REQUIRED',scope)

    def test_installed_command_selection_and_export(self):
        from dcatpfi_tools import b3_public_names as names, service_entry, service_install
        from dcatpfi_tools.b3_registry import cfe_text
        from contextlib import redirect_stdout,redirect_stderr
        from io import StringIO
        from fault_injection.b3.service_quant_roles import signed_offset
        w8='weight.requant_bias'
        self.assertNotIn(names.PACKED_COMMAND,names.service_public_names())
        self.assertEqual(signed_offset(names.service_public_names()[w8]['internal_name'])[1],8)
        self.assertRaisesRegex(ValueError,'MIXED_RESIDENT',names.command_catalogue,
                               {w8,names.PACKED_COMMAND})
        self.assertRaisesRegex(ValueError,'MIXED_RESIDENT',cfe_text,{w8},resident_task=names.RESIDENT_CODES)
        self.assertNotIn('--module-glob',cfe_text())
        self.enterContext(patch.object(service_install,'check_owners',return_value=None))
        self.enterContext(patch.dict(os.environ,DCAT_DEDICATED_DP='isolated-q4-2x2',
                                    DCAT_DEDICATED_RECOVERY=ep.POLICY))
        for k in ('DCAT_CAPABILITY_DEPLOYMENT','DCAT_B3_URL'):
            os.environ.pop(k,None)
        for task in (names.RESIDENT_CODES,names.RESIDENT_SCALES):
            public,entry=names.resident_entry(task)
            os.environ['DCAT_DEDICATED_TASK']=task
            path=self.file.parent/(task+'.txt')
            with patch.object(sys,'argv',['dcatpfi-registry','export-cfe','--output',str(path)]), \
                    redirect_stdout(StringIO()),redirect_stderr(StringIO()):
                for key,value in (('DCAT_B3_URL','http://127.0.0.1'),('DCAT_DEDICATED_RECOVERY',''),
                                  ('DCAT_DEDICATED_DP','isolated-q4-2x1')):
                    with patch.dict(os.environ,{key:value}):
                        self.assertEqual(service_entry.registry(),4)
                        self.assertFalse(path.exists())
                self.assertEqual(service_entry.registry(),0)
            lines=path.read_text().splitlines()
            self.assertEqual([x for x in lines if x.startswith('mechanism = ')],['mechanism = '+public])
            self.assertEqual([x for x in lines if x.startswith('+ = ')],
                             ['+ = dcatpfi-registry enable #mechanism# --module-glob '+ep.FILTER['module_glob']])
            self.assertIn('restart',' '.join(lines))
            self.assertEqual(names.command_catalogue({public})[public],entry)

    def test_weight_transfer_preserves_version_on_inference_call(self):
        from fault_injection.b3.service_expert_code_write import _WeightBlocks
        from fault_injection.b3.service_persistent_write import Offset
        import torch
        for dtype,bits,gain in ((torch.int32,4,6),(torch.int8,8,96)):
            tensor=torch.zeros((1,1,65536//torch.empty((),dtype=dtype).element_size()+1),dtype=dtype)
            size=tensor.untyped_storage().nbytes()
            before=tensor._version
            with torch.inference_mode():
                blocks=_WeightBlocks(tensor,Offset(bits,gain),size)
                pos=0
                for raw in blocks.inputs():
                    blocks.write(pos,raw,b'\x7f'*len(raw))
                    pos+=len(raw)
                self.assertEqual(pos,size)
                self.assertEqual(tensor._version,before+2)
                self.assertEqual(tensor.numpy().tobytes(),b'\x7f'*size)

    def test_all_declared_w4_code_layers(self):
        self.run_scope(ep.W4_CODE)

    def test_all_declared_layers_through_both_engines(self):
        self.run_scope(ep.SCALE_NAME)

    def run_scope(self,name):
        data=self.grant(name)
        def stage(stage,**kw):
            return wire([w.enable(stage,self.ctx,name,self.op,dict(data,**kw)) for w in self.owners])
        proposals=stage('proposal')
        group=ExpertWriteGroup.review(self.census,self.view['identity'],self.rows,proposals,
                                      operation=self.op,name=name)
        from fault_injection.b3.service_snapshot_ownership import Owners
        groups=Owners.bind(self.census,self.view['identity']).tp
        tx=ColumnCommit(group,self.ctx,groups=groups,boots=self.boots)
        record=wire(ep.as_group(tx.group))
        altered=wire(record)
        altered['body']['restart_key'][1]='not-the-owner'
        self.assertRaises(ValueError,ep.from_group,altered,self.ctx,name,self.op)
        votes=stage('prepared',review=record)
        self.assertTrue(all(w.reader.inventory is w.inventory for w in self.owners))
        self.assertEqual(tx.prepare(votes)['actual_copies'],0)
        applied=stage('applied',votes=votes)
        counts=tx.wrote(applied)
        layers=tuple(s.layer for s in self.owners[0].inventory.layers)
        self.assertEqual(layers,tuple(range(40)))
        self.assertEqual(counts['logical_projections'],len(layers)*256*3)
        self.assertGreater(counts['actual_copies'],0)
        acks,observed,stops=[],[],[]
        off=replace(self.ctx,action='disable')
        for i,w in enumerate(self.owners):
            with ExitStack() as stack:
                replay=Replay(w.reader,stack)
                acks.append(w.enable('attached',self.ctx,name,self.op,dict(data,readbacks=applied)))
                if i==3:
                    # Cleanup remains possible when the original permit has expired.
                    self.file.chmod(0o600)
                    self.file.unlink()
                for layer in replay.layers:
                    layer.forward()
                observed.append(w.observe())
                self.assertEqual(len(observed[-1]),len(layers))
                stops.append(w.stop(off,name,'stop'))
                self.assertFalse(w.binding)
                self.assertEqual(w.phase,'restart_pending')
                self.assertRaises(ValueError,w.enable,'proposal',self.ctx,name,'late',data)
        tx.attached(wire(acks))
        evidence=tx.consumed(wire(observed))
        self.assertEqual(evidence['layer_pairs'],len(layers)*24)
        self.assertEqual(evidence['remote_to_idle'],len(layers)*12)
        hold=tx.stopped(off,'stop',wire(stops))
        self.assertEqual((hold['stop_proven'],hold['traffic_released'],hold['recovery_proven']),
                         (True,False,False))

    def test_stages_through_the_exclusive_controller(self):
        self.check_packed_cli(False)

    def test_registry_through_the_exclusive_controller(self):
        self.check_packed_cli(True)

    def test_dcat_queries_after_detail_limit_and_restart_fence(self):
        # Keep the full four-Worker, 40-layer path. Only shorten the detail
        # budget; each new dispatch must still reach the real owner counters.
        with patch('fault_injection.b3.service_expert_join.SAMPLE_STEPS',1):
            data=self.through_cli(False,ep.W4_CODE,rollover=True)
        self.assertTrue(data['stopped']['restart_required'])
        self.assertFalse(data['stopped']['traffic_released'] or data['stopped']['recovery_proven'])

    def check_packed_cli(self,registry):
        from tools.service_validation import paired_resident as review
        data=self.through_cli(registry,ep.W4_CODE)
        result=review.replay(**dict(data,raw_query=None),variant=ep.W4_CODE)
        self.assertTrue(result['reads']['same_query_evidence'])
        self.assertEqual(result['variant'],ep.W4_CODE)
        self.assertTrue(result['reads']['reader_records_replayed'])
        self.assertFalse(result['recovery_proven'])
        self.assertRaisesRegex(ValueError,'COLUMN_VARIANT',review.replay,**data)
        data['show']['ranks'][1]['value']['recipe']['gain']=96
        self.assertRaisesRegex(ValueError,'COLUMN_PACKED_CONTRACT',review.replay,**data,variant=ep.W4_CODE)

    def through_cli(self,registry,name=ep.SCALE_NAME,*,capture=None,rollover=False):
        from types import SimpleNamespace as NS
        from copy import copy
        from test_dedicated_wide import in_process
        from dcatpfi_tools import service_dedicated as dp
        self.assertIs(calls,sys.modules[calls.__name__])
        from dcatpfi_tools import b3_cli, b3_registry
        from contextlib import redirect_stdout
        from io import StringIO
        import torch
        from dcatpfi_tools.b3_public_names import RESIDENT_CODES, RESIDENT_SCALES, resident_entry
        task=RESIDENT_CODES if name==ep.W4_CODE else RESIDENT_SCALES
        public,metadata=resident_entry(task)
        self.assertEqual(metadata['internal_name'],name)
        self.grant(name)
        permit_bytes=self.file.read_bytes()
        root=self.file.parent
        paused=False
        log=[]
        local=self.view['frontend']
        by_rank={w.rank:w for w in self.owners}
        frames={}
        tp=self.census['tp']
        # Separate native operator objects on each CPU owner.
        for w in self.owners:
            w.inventory.ops=copy(w.inventory.ops)
        def encoder():
            return dict(request_inputs=0,caches=dict(encoder_outputs=0))

        from dcatpfi_tools import service_dedicated_worker as worker
        def rpc(w,method,stage,data):
            cache,runner,x,_=w.args
            replica=x['replica']
            def group(axis):
                ids=replica[axis]
                if axis=='dp':
                    actual=w.inventory.layers[0].module.moe_config.dp_group
                    self.assertEqual(actual.ranks,ids)
                    actual.rank,actual.world_size,actual.rank_in_group=w.rank,len(ids),ids.index(w.rank)
                    return actual
                return NS(rank=w.rank,ranks=ids,world_size=len(ids),rank_in_group=ids.index(w.rank))
            world=NS(**{'get_'+k+'_group':(lambda axis=k:group(axis)) for k in ('world','tp','dp','ep')})
            config=runner.vllm_config.parallel_config
            config.data_parallel_rank=replica['engine']
            config.enable_elastic_ep=config.enable_dbo=False
            config.prefill_context_parallel_size=config.decode_context_parallel_size=1
            host=worker.DedicatedWorker()
            host.rank=replica['worker_rank']
            host.model_runner=runner
            host._dcat_projection_cache=(cache,None)
            host._dcat_service_identity=x
            host._dcat_resident=w
            with patch.object(worker,'environment',return_value=root), \
                    patch.object(worker,'worker',return_value=encoder()), \
                    patch.dict(sys.modules,{'vllm.distributed.parallel_state':world}), \
                    patch.object(torch,'npu',NS(synchronize=lambda:None),create=True):
                return getattr(host,method)(stage,wire(data))

        async def status(stage,**payload):
            return [rpc(w,'dcat_service',stage,dict(boots=self.boots,**payload)) for w in self.owners]

        async def utility(method,*args):
            nonlocal paused
            log.append(method)
            if method=='is_scheduler_paused':
                return [paused,paused]
            if method=='has_work':
                return [False,False]
            if method=='is_running':
                return [True,True]
            if method=='pause_generation':
                self.assertTrue(not paused and not (root/'open').exists() and args==('wait',False))
                paused=True
            elif method=='resume_scheduler':
                self.assertTrue(paused)
                paused=False
            elif method=='reset_prefix_cache':
                self.assertTrue(paused)
                return [True,True]
            elif method=='collective_rpc':
                stage,data=args[2]
                self.assertTrue(paused and not (root/'open').exists())
                log.append(stage)
                hold=dp.read_record(root/'hold')
                result=[]
                for e in local['engines']:
                    rows=[]
                    for r in reversed(tp[e]):
                        w=by_rank[r]
                        if stage=='attached':
                            replay=Replay(w.reader,self.enterContext(ExitStack()))
                            frames[r]=replay,torch.ops._C_ascend,calls.local_schedule
                            self.assertEqual(calls.local_schedule.__module__,Replay.__module__)
                        item=rpc(w,'dcat_visual_step',stage,data)
                        rows.append(wire(item))
                    result.append(rows)
                return result
            else:
                self.assertEqual(method,'reset_encoder_cache')
            return [None,None]

        nonces=[]
        async def barrier(census,operation):
            nonces.append(len(nonces)+1)
            q=dict(query=dict(run=self.ctx.service,operation=operation,nonce=str(nonces[-1])),
                   run=self.ctx.service,api=0,pid=self.view['api_pid'],boot=self.view['api_boot'],
                   accepted=5,complete=5,inflight=0,unfinished=0,failed=False)
            return {0:q}
        client=NS(call_utility_all_async=utility)
        discovery=NS(front=local,groups=tp,members=self.ranks,identity=self.view['identity'],
                     client=client,engine=NS(engine_core=client),rpc=status,args=None,boots=self.boots)
        gate=NS(root=root,index=0,local=discovery,inflight=0,completed=0,confirm=barrier,quarantined=False)
        gate.abort=lambda reason:dp.PairGate.abort(gate,reason)
        dp.save(root/'open',dict(run=self.ctx.service))
        self.enterContext(patch.dict(os.environ,DCAT_SERVICE_PROFILE='q4',DCAT_DISCOVERY_RUN_ID=self.ctx.service,
                                    DCAT_DEDICATED_TASK=task,
                                    DCAT_DEDICATED_RECOVERY=ep.POLICY,DCAT_DEDICATED_DP='isolated-q4-2x2'))
        self.enterContext(patch.object(dp,'lease',in_process))
        self.enterContext(patch.object(dp,'frontend',return_value=local))
        controller=dp.PairedControl(gate,self.census)
        def run(action,**kw):
            return asyncio.run(controller.command(action,kw))
        request=dict(name=name,owner=self.ctx.owner)
        other=RESIDENT_CODES if task==RESIDENT_SCALES else RESIDENT_SCALES
        with patch.dict(os.environ,DCAT_DEDICATED_TASK=other):
            self.assertRaisesRegex(ValueError,'EP_RESIDENT_CONTROL',run,'status')
        self.enterContext(patch.dict(os.environ,DCAT_B3_OPERATIONS=str(root/'ops')))
        os.environ.pop('DCAT_CAPABILITY_DEPLOYMENT',None)
        def command(cli,verb,*args):
            from dcatpfi_tools.records import section
            selector=section(public) if registry and capture is not None else public
            captured=StringIO()
            requests=[]
            def transport(action,payload):
                requests.append(action)
                return run(action,**payload)
            with redirect_stdout(captured):
                code=cli.main([verb,selector,*args],names={public},transport=transport)
            if verb in ('query','status'):
                self.assertEqual(requests,['status'])
                self.assertIn('逐层读者记录',captured.getvalue())
            elif verb in ('clean','disable'):
                self.assertEqual(requests,['status','clean'])
            out=captured.getvalue()
            receipt=Path(out.split('JSON_FILE=')[-1].strip())
            self.assertEqual(receipt.parent,(root/'ops'))
            if capture is not None:
                capture([verb,selector,*args],code,receipt)
            result=json.loads(receipt.read_text(encoding='utf8'))
            self.assertEqual(code,result['exit_code'])
            if code in (0,5):
                self.assertIn('重启',out)
            return result
        cli=b3_registry if registry else b3_cli
        listing=StringIO()
        with redirect_stdout(listing):
            rc=cli.main(['list'],names={public},transport=lambda action,payload:run(action,**payload))
        if capture is not None:
            capture(['list'],rc,Path(listing.getvalue().split('JSON_FILE=')[-1].strip()))
        self.assertEqual(rc,0,listing.getvalue()[:220])
        self.assertIn(public,listing.getvalue())
        self.assertIn('重启',listing.getvalue())
        self.assertNotIn('weight.requant_bias',listing.getvalue())
        self.assertEqual(run('enable',name='b3.row2.weight_requant',owner=self.ctx.owner,
                             target_filter=ep.FILTER)['exit_code'],4)
        shown=command(cli,'show')
        self.assertEqual(shown['exit_code'],0,shown.get('code'))
        recipe=shown['ranks'][0]['value']['recipe']
        self.assertEqual((recipe['execution_scope'],recipe['recovery']),('all_routed_w4_only',ep.POLICY))
        self.assertIn('重启',recipe['restore'])
        self.assertEqual(recipe['name'],name)
        if name==ep.W4_CODE:
            self.assertEqual((recipe['gain'],recipe['encoding_bits'],recipe['dedicated_only']),(6,4,True))
            self.assertIs(type(recipe['gain']),int)
            self.assertFalse(recipe['qualification_granted'])
        self.assertEqual(len(shown['ranks'][0]['value']['targets']),40)
        self.assertEqual(run('enable',**request)['exit_code'],4)
        self.assertFalse(log)
        reply=command(cli,'enable' if registry else 'inject','--module-glob',ep.FILTER['module_glob'])
        self.assertEqual(reply['exit_code'],0,reply.get('code',reply.get('reason')))
        self.assertLess(len(json.dumps(reply,allow_nan=False).encode()),8*1024*1024)
        self.assertTrue((root/'open').exists() and not paused)
        self.assertEqual(log.count('attached'),1)
        self.assertEqual(run('enable',target_filter=ep.FILTER,**request)['exit_code'],4)
        self.assertEqual(log.count('applied'),1)
        status0=run('status')
        self.assertEqual(status0['exit_code'],0,status0.get('code'))
        self.assertNotIn('resident_reads',status0)
        self.assertEqual(status0['ranks'][0]['value']['report']['reason'],'NO_DISPATCH')
        no_calls=asyncio.run(status('status'))
        no_calls[-1]['report']['columns'][0]['boot']='old'
        self.assertRaisesRegex(ValueError,'EP_RESIDENT_STATUS',ep.summarize,controller.column_commit,no_calls)
        def forward():
            for r,(replay,ops,schedule) in frames.items():
                with patch.object(torch.ops,'_C_ascend',ops),patch.object(calls,'local_schedule',schedule):
                    for layer in replay.layers:
                        layer.forward()
                self.assertIsNone(by_rank[r].reader.session.first_failure)
        forward()
        raw_query=wire(asyncio.run(status('status')))
        with patch('fault_injection.b3.service_expert_layers.RAW_PER_LAYER',1):
            limited=run('status')
        self.assertNotIn('resident_reads',limited)
        self.assertEqual(limited['resident_reads_unavailable'],'EP_LAYER_RAW')
        self.assertFalse(gate.quarantined)
        self.assertIn('无法独立复核读者',' '.join(
            b3_cli.render(NS(name=public,verb='query'),limited)))
        observed=command(cli,'status' if registry else 'query')
        self.assertEqual(observed['exit_code'],0,observed.get('code'))
        self.assertEqual(len(observed['resident_reads']['workers']),4)
        self.assertIsNone(controller._resident_query)
        partial=wire(observed)
        partial['ranks'][2]['value']['owner']='lost'
        checked=b3_cli.execute(NS(name=name,verb='query'),lambda *_:partial)
        self.assertEqual(checked['code'],'EP_RESIDENT_STATUS')
        from dcatpfi_tools import service_ep_wire as wire_api
        from io import BytesIO
        raw=wire_api._json(observed)
        head,*pages=wire_api.segments('status',raw,8<<20)
        self.assertEqual(len(pages),4)
        limit=max(len(head),*map(len,pages))
        self.assertLess(limit,len(raw))
        self.assertEqual(wire_api.read_pages(BytesIO(b''.join(pages)),'status',json.loads(head),limit),observed)
        for invalid in (pages[:-1],pages[::-1],[pages[0]]*4):
            with self.assertRaisesRegex(ValueError,'SERVICE_INCOMPLETE_REPLY'):
                wire_api.read_pages(BytesIO(b''.join(invalid)),'status',json.loads(head),limit)
        self.assertRaises(ValueError,wire_api.segments,'clean',raw,8<<20)
        summary=observed['ranks'][0]['value']['report']['service_totals']
        self.assertEqual((summary['steps'],summary['tokens'],summary['remote_to_idle']),(1,3,480))
        traffic=[r['value']['report'] for r in observed['ranks']]
        self.assertEqual(sum(r['owner_pairs']['actual_pairs'] for r in traffic),960)
        self.assertEqual(sum(r['owner_pairs']['remote_idle'] for r in traffic),480)
        self.assertTrue(all(r['attempts']['hits']==40 for r in traffic))
        self.assertTrue(all(r['actual_consumption'] and r['changed_operand_read']
                            and not r['final_contribution_proven'] for r in traffic))
        self.assertTrue(all(len(r['layer_reads'])==40 for r in traffic))
        self.assertTrue(all(len(set(x['orders'] for x in r['layer_reads']))==1 for r in traffic))
        self.assertTrue(all(r['value']['targets'][0]['applied']==40 for r in observed['ranks']))
        if rollover:
            for steps in (2,3):
                forward()
                observed=command(cli,'query')
                self.assertEqual(observed['active_key'],reply['active_key'])
                traffic=[r['value']['report'] for r in observed['ranks']]
                self.assertEqual(len(traffic),4)
                summary=traffic[0]['service_totals']
                self.assertEqual((summary['steps'],summary['retained_steps'],summary['sampled_tokens']),
                                 (steps,1,3))
                self.assertEqual((summary['tokens'],summary['layer_pairs'],summary['remote_to_idle']),
                                 (3*steps,960*steps,480*steps))
                for row in traffic:
                    self.assertTrue(row['joined'] and row['changed_operand_read'] and row['hits_lower_bound'])
                    self.assertFalse(row['sample_complete'] or row['final_contribution_proven'])
                    self.assertEqual((row['attempts']['hits'],row['attempts']['consumed'],
                                      row['unobserved_hit_checks']),(40,40*steps,40*(steps-1)))
                    self.assertEqual(row['owner_pairs']['actual_pairs'],240*steps)
                self.assertTrue((root/'open').exists() and not gate.quarantined and not paused)
            raw_query=wire(asyncio.run(status('status')))
        self.file.chmod(0o600)
        self.file.unlink()
        key=wire(controller.current)
        self.assertEqual(run('clean',expected=dict(key,owner='stale'))['exit_code'],4)
        end=command(cli,'disable' if registry else 'clean')
        self.assertEqual(end['code'],ep.POLICY,end['code'])
        self.assertTrue(end['stop_proven'] and gate.quarantined and paused)
        self.assertNotIn('resident_reads',end)
        self.assertTrue(all('columns' not in r['report'] for r in end['evidence']['prepared_workers']))
        disclosure=b3_cli.render(NS(name=public,verb='clean'),end)
        self.assertIn('全组已停止改写',disclosure[1])
        unresolved=b3_cli.render(NS(name=public,verb='clean'),dict(end,stop_proven=False))
        self.assertIn('未证实',unresolved[1])
        self.assertFalse((root/'open').exists() or end['traffic_released'] or end['recovery_proven'])
        self.assertEqual((log.count('applied'),log.count('resume_scheduler')),(2,1))
        self.assertEqual(run('clean',expected=key)['code'],ep.POLICY)
        self.assertEqual(log.count('applied'),2)
        return dict(apis=wire([self.view]),expected=self.expected,installed='b'*64,run=self.ctx.service,
                    program='dcatpfi-registry' if registry else 'dcat',permit_bytes=permit_bytes,
                    show=shown,opened=reply,query=observed,stopped=end,raw_query=raw_query)


class ReaderWindow(unittest.TestCase):
    """One real CPU owner transaction per mode, with a simulated DP gather."""

    def exercise(self,steps,keep,variant):
        from test_ep_commit import FourOwners
        setup=FourOwners()
        self.addCleanup(setup.doCleanups)
        setup.setUp()
        tx,off,views,applied=setup.active(variant)
        reports=[]
        acks=[]
        stops=[]
        for view in views:
            with ExitStack() as stack:
                model=Replay(view,stack,detail=bool(keep))
                acks.append(view.activate(wire(applied)))
                for _ in range(steps):
                    for layer in model.layers:
                        layer.forward()
                    self.assertIsNone(view.session.first_failure)
                track=view.session.report()
                self.assertEqual(len(track),1)
                self.assertEqual(len(track[0]['records']),keep)
                self.assertEqual(track[0]['stream']['physical_rows'],steps*6)
                reports.append(dict(rank=view.owner.rank,boot=view.owner.boot,synchronized=True,
                    report=dict(recovery=ep.POLICY,idle=False,steps=steps,pins=len(view.session.pins),
                                columns=track)))
                stops.append(view.stop(off,'close-1'))
        tx.attached(wire(acks))
        observations=wire(reports)
        ep.summarize(tx,observations)
        joined=[x['report'] for x in observations]
        service=joined[0]['service_totals']
        self.assertEqual((service['steps'],service['tokens'],service['layer_pairs'],
                          service['remote_to_idle']),(steps,3*steps,24*steps,12*steps))
        self.assertEqual((service['retained_steps'],service['sampled_tokens']),(keep,3*keep))
        self.assertFalse(service['sample_complete'])
        for row in joined:
            self.assertTrue(row['joined'] and row['actual_consumption'] and row['changed_operand_read'])
            self.assertTrue(row['hits_lower_bound'])
            self.assertEqual(row['unobserved_hit_checks'],steps-keep)
            self.assertEqual((row['attempts']['hits'],row['attempts']['consumed']),(keep,steps))
            self.assertEqual(row['owner_pairs']['actual_pairs'],6*steps)
            for counts in row['operand_pairs'].values():
                self.assertEqual(sum(counts.values()),6*steps)
            self.assertFalse(row['final_contribution_proven'])
        tracks=[r['report']['columns'] for r in reports]
        for key in ('reads','slots','column','schedule'):
            bad=wire(tracks)
            s=bad[-1][0]['stream']
            if key=='reads':
                s[key][0]['receipt']='0'*64
            elif key=='slots':
                s[key][0]+=1
            elif key=='column':
                s[key].reverse()
            else:
                s[key]='0'*64
            self.assertRaises(ValueError,tx.group.reconcile_columns,tx.applied,bad)
        for track in tracks:
            track[0].pop('stream')
        self.assertRaises(ValueError,tx.group.reconcile_columns,tx.applied,tracks)
        pending=tx.stopped(off,'close-1',wire(stops))
        self.assertTrue(pending['stop_proven'] and pending['restart_required'])
        self.assertFalse(pending['release_allowed'] or pending['recovery_proven'])
        return service

    def test_ordinary_and_prefix_exhaustion_preserve_pair_counts(self):
        with patch('fault_injection.b3.service_expert_join.SAMPLE_STEPS',1):
            for variant in (ep.W4_CODE,ep.SCALE_NAME):
                ordinary=self.exercise(3,0,variant)
                sampled=self.exercise(3,1,variant)
                self.assertEqual(ordinary['operand_pairs'],sampled['operand_pairs'])

    def test_legacy_complete_reports_still_use_original_replay(self):
        from test_ep_commit import FourOwners
        setup=FourOwners()
        self.addCleanup(setup.doCleanups)
        setup.setUp()
        tx,off,acks,rows,stops=setup.replay(ep.W4_CODE)
        tx.attached(acks)
        for track in rows:
            del track[0]['stream']
        result=tx.consumed(rows)
        self.assertEqual(result['layer_pairs'],24)
        self.assertNotIn('owner_layers',result)
        self.assertTrue(tx.stopped(off,'close-1',stops)['restart_required'])
