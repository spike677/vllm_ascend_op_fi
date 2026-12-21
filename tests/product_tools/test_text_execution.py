"""CPU loop from the CLI through the actual paired controller, Worker and readback."""
import asyncio
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from dcatpfi_tools import service_dedicated as dp, service_dedicated_worker as worker
from dcatpfi_tools import b3_cli, b3_registry
from dcatpfi_tools.b3_public_names import service_public_names
from tools.service_validation import paired_text, paired_q4
from test_dedicated_wide import in_process
import test_paired_q4 as q4
import test_text_replica as fixture
from test_service_replicas import group


def wire(item):
    return json.loads(json.dumps(item))


class Entry(unittest.TestCase):
    def setUp(self):
        c=self.case=fixture.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        parent=q4.Deployment()
        self.addCleanup(parent.doCleanups)
        asyncio.run(parent.asyncSetUp())
        self.settings=dict(run=c.owners.service,installed='b'*64,expected=parent.expected)
        self.view=view=parent.apis[0]
        view['identity']=c.ids
        self.root=c.temp.parent
        self.enterContext(patch.dict(os.environ,DCAT_B3_OPERATIONS=str(self.root/'ops')))
        os.environ.pop('DCAT_CAPABILITY_DEPLOYMENT',None)
        self.enterContext(patch.object(dp,'lease',in_process))
        self.enterContext(patch.object(dp,'frontend',return_value=view['frontend']))
        self.enterContext(patch.object(worker,'environment',return_value=self.root))
        self.enterContext(patch.object(worker,'worker',return_value=dict(request_inputs=0,caches=dict(encoder_outputs=0))))
        self.enterContext(patch.object(torch,'npu',NS(synchronize=lambda:None),create=True))
        self.enterContext(fixture.framework_modules({'torch_npu':NS()}))
        self.names=self.configure(c)
        self.hosts={}
        for x,r,inv in zip(c.ids,c.runners,c.inv):
            h=worker.DedicatedWorker()
            h.rank=x['replica']['worker_rank']
            h.model_runner=r
            h._dcat_service_identity=x
            h._dcat_text=inv
            self.hosts[x['rank']]=h
        self.paused=False
        self.fail_stage=None
        self.calls=[]
        self.blocked=False
        self.nonce=0
        self.answers=0
        client=NS(call_utility_all_async=self.utility)
        async def rpc(stage,**args):
            return [self.local(r,'dcat_service',stage,dict(boots=c.boots,**args)) for r in c.rank]
        names=self.names
        view['sites']=asyncio.run(rpc('resolve',names=names))
        census=paired_q4.startup([view],**self.settings)
        self.groups=census['tp']
        discovery=NS(front=view['frontend'],groups=self.groups,members=c.rank,identity=c.ids,
                     client=client,engine=NS(engine_core=client),rpc=rpc,args=None,boots=c.boots)
        gate=self.gate=NS(root=self.root,index=0,local=discovery,inflight=0,completed=0,
                          confirm=self.barrier,quarantined=False)
        gate.abort=lambda reason:dp.PairGate.abort(gate,reason)
        dp.save(self.root/'open',dict(run=c.owners.service))
        self.ctl=dp.PairedControl(gate,census)
        import time
        grant=dict(scope='isolated-development',expires=int(time.time())+600,boots=c.boots,
            targets={n:{str(w['rank']):w['sites'][n]['witness'] for w in view['sites']} for n in names})
        raw=json.dumps(grant,sort_keys=True).encode()
        c.temp.write_bytes(raw)
        c.temp.chmod(0o400)
        self.files={'startup':wire([view]),'permit-scope':dict(grant,sha256=sha256(raw).hexdigest())}
        self.command('catalogue',['dcat','list'])

    def local(self,rank,method,stage,data):
        host=self.hosts[rank]
        g=host._dcat_service_identity['replica']
        state=NS(**{'get_'+k+'_group':(lambda axis=k:group(g[axis],rank))
                    for k in ('world','tp','ep','dp')})
        with fixture.framework_modules({**getattr(host.model_runner,'loaded',{}),'vllm.distributed.parallel_state':state}):
            return wire(getattr(host,method)(stage,wire(data)))

    async def barrier(self,census,op):
        self.nonce+=1
        v=self.view
        run=census['run']
        total=self.gate.completed
        return {0:dict(query=dict(run=run,operation=op,nonce=str(self.nonce)),run=run,api=0,
                        pid=v['api_pid'],boot=v['api_boot'],accepted=total,complete=total,
                        inflight=0,unfinished=0,failed=False)}

    async def utility(self,method,*args):
        if method=='is_scheduler_paused':
            return [self.paused]*2
        if method=='has_work':
            return [False,False]
        if method=='is_running':
            return [True,True]
        if method=='pause_generation':
            self.assertEqual(args,('wait',False))
            self.assertFalse(self.paused or (self.root/'open').exists())
            self.paused=True
        elif method=='resume_scheduler':
            self.assertTrue(self.paused)
            self.paused=False
        elif method=='reset_prefix_cache':
            self.assertTrue(self.paused)
            return [True,True]
        elif method=='collective_rpc':
            self.assertTrue(self.paused and not (self.root/'open').exists())
            stage,data=args[2]
            self.calls.append(stage)
            replacement=None
            if self.fail_stage==stage:
                self.fail_stage=None
                replacement=self.replace_target()
            with replacement or nullcontext():
                return [[self.local(r,'dcat_visual_step',stage,data) for r in reversed(self.groups[e])]
                        for e in self.view['frontend']['engines']]
        else:
            self.assertEqual(method,'reset_encoder_cache')
        return [None,None]

    def doc(self,tag):
        return self.files[tag]

    def started(self,label):
        return any(tag.startswith(label+'-') for tag in self.files)

    def isolate(self):
        self.blocked=True

    def request(self,action,payload):
        return wire(asyncio.run(self.ctl.command(action,payload)))

    def command(self,tag,argv):
        output=io.StringIO()
        cli=b3_cli if argv[0]=='dcat' else b3_registry
        with redirect_stdout(output):
            code=cli.main(argv[1:],names=set(service_public_names(model='q4')),transport=self.request)
        self.files[tag+'-command']=dict(argv=argv,exit=code)
        target=Path(output.getvalue().split('JSON_FILE=')[-1].strip())
        self.assertEqual(target.parent,self.root/'ops',output.getvalue()[-260:])
        self.files[tag]=json.loads(target.read_bytes())

    def status(self,tag):
        self.files[tag]=self.request('status',{})

    idle=status

    def configure(self,c):
        return fixture.adapter.NAMES

    def replace_target(self):
        owner=self.case.runners[-1].owner
        # Refuse just this install. Restoring the original method before
        # rollback is necessary for the pinned binding to pass its audit.
        return patch.object(owner,'_project_qkv_gate',lambda x,p:None)

    def drive(self,i,key,data):
        self.assertEqual(data['max_tokens'],4)
        # A long prefill is split just before the trigger, followed by decode.
        long=i>=10
        n=4097 if long else 3
        split=[list(range(4096)),[4096]] if long else [list(range(n))]
        for idx,r in enumerate(self.case.runners):
            if idx//2==self.answers%2:
                for pos in split+[[p] for p in range(n,n+3)]:
                    r.execute_model(fixture.batch(key,pos))
            else:
                r.execute_model(fixture.batch(positions=()))
        return n

    def infer(self,tag,endpoint,items):
        self.assertTrue((self.root/'open').exists() and not self.paused and not self.blocked)
        self.files[tag]=[]
        for i,body in items:
            data=json.loads(body)
            self.assertEqual(data['model'],paired_q4.SERVED)
            self.answers+=1
            key='request-'+str(self.answers)
            n=self.drive(i,key,data)
            ids=[3,4,5,6]*(data['max_tokens']//4)
            info=dict(id=key,object='chat.completion',model=paired_q4.SERVED,prompt_token_ids=[1]*n,
                usage=dict(prompt_tokens=n,completion_tokens=len(ids),total_tokens=n+len(ids),prompt_tokens_details=dict(cached_tokens=0)),
                choices=[dict(index=0,message=dict(content='test'),token_ids=ids)])
            self.files[tag].append(dict(index=i,input_sha256=sha256(body).hexdigest(),response=info,
                                        tokens=ids,text='test',reasoning=''))
            self.gate.completed+=1

    def variant(self,name):
        public,=[p for p,t in service_public_names(model='q4').items() if t['internal_name']==name]
        return dict(self.settings,variant=name,public=public)

    def test_entries(self):
        for name in self.names:
            for program in ('dcat','dcatpfi-registry'):
                result=paired_text.execute_entry(self,**self.variant(name),program=program)
                self.assertTrue(result['triggered'] and result['changed_all_workers'] and result['state_restored'])
                self.assertFalse(self.blocked or self.paused)
                self.assertEqual(result['stats']['effective'],0)
            review=paired_q4.review(self.doc,**self.variant(name))
            self.assertFalse(review['qualification_granted'])
        self.assertEqual(self.calls.count('applied'),4*len(self.names))

    def test_members_compare_binding_not_runner_file(self):
        verify=dp.local_adapter().verify_sites
        group,identity=self.case.owners,self.view['identity']
        for name in self.names:
            records=[wire(row['sites'][name]) for row in self.view['sites']]
            self.assertIn('upstream',records[-1])
            before=verify(records,group,identity,name)
            module='vllm_ascend.worker.v2.model_runner'
            records[-1]['upstream']=dict(measured={module:'a'*64},unverified=[module])
            self.assertEqual(verify(records,group,identity,name),before)
            bad=wire(identity)
            bad[-1]['software']['sha256']='0'*64
            with self.assertRaises(ValueError):
                verify(records,group,bad,name)

    def test_rank_refuses_after_prepare(self):
        self.fail_stage='applied'
        name=self.names[0]
        label='dcat-'+self.variant(name)['public'].split('.')[-1]
        with self.assertRaisesRegex(ValueError,'TEXT_COMMAND'):
            paired_text.execute_entry(self,**self.variant(name),program='dcat')
        self.assertTrue(self.blocked)
        self.assertEqual(self.calls,['drained','applied','rolled_back','verify'])
        self.assertTrue(all(w._dcat_binding.audit()['idle_audit'] for w in self.hosts.values()))
        self.assertEqual(self.files[label+'-open']['outcome'],'rolled_back')


class LayeredEntry(unittest.TestCase):
    def test_all_declared_layers_both_entries(self):
        class Many(Entry):
            def configure(self,c):
                fixture.bind_many(c)
                return super().configure(c)
        case=Many()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.test_entries()
        for h in case.hosts.values():
            for a in h.model_runner.calls:
                self.assertNotIn('forward',vars(a.rotary_emb))
                self.assertNotIn('_forward_prepared',vars(a.rotary_emb))


class StaleTextEntry(unittest.TestCase):
    def test_unrecovered_method_keeps_service_isolated(self):
        c=Entry()
        self.addCleanup(c.doCleanups)
        c.setUp()
        def permanent():
            c.case.runners[-1].owner._project_qkv_gate=lambda x,p:None
        c.replace_target=permanent
        c.fail_stage='applied'
        with self.assertRaisesRegex(ValueError,'TEXT_COMMAND'):
            paired_text.execute_entry(c,**c.variant('b3.row18.norm_output'),program='dcat')
        self.assertEqual(c.calls,['drained','applied','rolled_back'])
        self.assertTrue(c.gate.quarantined and c.blocked and c.paused)
        self.assertFalse((c.root/'open').exists())
        result=c.files['dcat-output_gain-open']
        self.assertIn('TEXT_BINDING_DRIFT',result['code'])
        self.assertTrue(result['recovery_required'])
        self.assertFalse(result['traffic_released'])
