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


def prepare_joint(owner, packed):
    owner.attn_output_gate=True
    owner.use_fused_qsa_prepare=True
    owner.fuse_indexer_projection=packed
    owner.indexer=NS(index_n_heads=4,index_head_dim=128,index_qk_proj=None if packed else object())
    owner.main_qkv_size=2*(owner.num_heads+owner.num_kv_heads)*owner.head_dim
    owner.index_qk_size=(owner.indexer.index_n_heads+1)*owner.indexer.index_head_dim


def joint(owner,projection,positions,gate_out,index_projection=None):
    # Match the real joint operator's Q, KV, index Q/K and packed PCP payload.
    n=projection.shape[0]
    h,d=owner.indexer.index_n_heads,owner.indexer.index_head_dim
    shape=((n,owner.num_heads*owner.head_dim),(n,2,owner.num_kv_heads*owner.head_dim),
           (n,h,d),(n,1,d))
    result=tuple(projection.new_zeros(s) for s in shape)+(torch.zeros(n,d//2+3,dtype=torch.int32),)
    if hasattr(owner,'alter_joint'):
        result=owner.alter_joint(result)
    owner.joint_result=result
    return result


def joint_proxy(owner):
    # Route one of Runner.calls through _run_qsa's joint branch while leaving
    # the installed owner and every bound method intact.
    def project(x,p):
        n=len(p)
        width=owner.main_qkv_size
        index=None
        if owner.fuse_indexer_projection:
            width+=owner.index_qk_size
        else:
            index=x.new_zeros((n,owner.index_qk_size))
        return owner._project_qkv_indexer_gate(x.new_zeros((n,width)),p,torch.empty_like(x),index)
    return NS(rotary_emb=owner.rotary_emb,_project_qkv_gate=project)


class JointPreparation(unittest.TestCase):
    def setUp(self):
        c=self.case=fixture.Replica()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.enterContext(patch.object(fixture.Owner,fixture.text.JOINT,joint,create=True))
        self.enterContext(patch.object(fixture.text,'capability_state',return_value=(None,True)))
        fixture.bind_many(c)
        for i,r in enumerate(c.runners):
            for j,a in enumerate(r.calls):
                prepare_joint(a,packed=j==1)
            c.inv[i]=fixture.adapter.Inventory(r,c.ids[i])
        self.runner=c.runners[0]
        self.owners=self.runner.calls[:]

    def activate(self,name):
        self.case.grant(name)
        return self.case.bind(name,0)

    def run_sites(self,*indices):
        self.runner.calls=[joint_proxy(a) if i in indices else a for i,a in enumerate(self.owners)]
        return self.runner.execute_model(fixture.batch())

    def test_partial_steps_and_return_to_visible_reader(self):
        for name in ('b3.row18.norm_output','b3.row30.norm_variance_over','b3.row30.norm_variance_under'):
            with self.subTest(name=name):
                b,stop=self.activate(name)
                out=self.run_sites(1)
                self.assertIs(out[1],self.owners[1].joint_result)
                out=self.run_sites(0,2)
                self.assertIs(out[0],self.owners[0].joint_result)
                self.run_sites()
                state=b.snapshot()
                self.assertFalse(state['first_failure'])
                self.assertEqual((state['joint_excluded'],state['joint_steps'],state['fused_steps']),(3,3,0))
                self.assertEqual([p['joint_excluded'] for p in state['points']],[1,1,1])
                self.assertEqual([p['reads'] for p in state['points']],[2,2,2])
                self.assertEqual((state['readers'],state['attempts']['hits'],state['missing']),(6,6,0))
                axes=state['replica_axis']['steps']
                self.assertEqual([a.get('joint_excluded',[]) for a in axes],[[1],[0,2],[]])
                self.assertEqual([[e[0] for e in a['edges']] for a in axes],[[0,2],[1],[0,1,2]])
                self.assertEqual([a['physical'] for a in axes],[4,4,4])
                self.assertEqual([a['changed_rows'] for a in axes],[6,3,9])
                self.assertTrue(b.step('drained',stop,name)['ready'])
                self.assertTrue(b.step('applied',stop,name)['bytes_verified'])
                self.assertTrue(b.audit()['idle_audit'])
                for a in self.owners:
                    self.assertNotIn(fixture.text.JOINT,vars(a))
                    self.assertNotIn('forward',vars(a.q_norm))
                    self.assertNotIn('forward',vars(a.rotary_emb))

    def test_all_hidden_is_not_a_read(self):
        b,_=self.activate('b3.row18.norm_output')
        self.run_sites(0,1,2)
        state=b.snapshot()
        self.assertFalse(state['first_failure'])
        self.assertEqual((state['missing'],state['readers'],state['attempts']['hits']),(1,0,0))
        step=state['replica_axis']['steps'][0]
        self.assertEqual(step['joint_excluded'],[0,1,2])
        self.assertNotIn('edges',step)
        self.assertEqual((step['physical'],step['changed'],step['changed_rows']),(4,0,0))

    def test_rotation_requires_its_own_reader(self):
        for name in ('b3.row6.position_clip','b3.row22.position_row_swap'):
            b,stop=self.activate(name)
            self.run_sites(1)
            state=b.snapshot()
            self.assertEqual(state['first_failure'],'TEXT_JOINT_REQUIRES_SEPARATE_CONSUMER')
            self.assertEqual((state['readers'],state['joint_excluded']),(1,0))
            self.assertTrue(b.step('applied',stop,name)['bytes_verified'])

    def test_bad_layout_after_an_ordinary_reader_fails(self):
        b,_=self.activate('b3.row18.norm_output')
        self.owners[1].main_qkv_size+=1
        self.run_sites(1)
        state=b.snapshot()
        self.assertEqual(state['first_failure'],'TEXT_JOINT_REQUIRES_SEPARATE_CONSUMER')
        self.assertEqual((state['readers'],state['joint_excluded'],state['attempts']['failed']),(1,0,1))

    def test_unexpected_norm_read_or_invalid_output_is_not_a_known_skip(self):
        name='b3.row18.norm_output'
        a=self.owners[1]
        def extra_read(result):
            a.q_norm(result[0].view(-1,a.num_heads,a.head_dim))
            return result
        for alter,code in ((extra_read,'TEXT_JOINT_READER_DRIFT'),
                           (lambda row:row[:-1]+(row[-1].float(),),'TEXT_JOINT_REQUIRES_SEPARATE_CONSUMER')):
            b,stop=self.activate(name)
            a.alter_joint=alter
            self.run_sites(1)
            state=b.snapshot()
            self.assertEqual(state['first_failure'],code)
            self.assertEqual((state['readers'],state['joint_excluded'],state['attempts']['failed']),(1,0,1))
            self.assertTrue(b.step('applied',stop,name)['bytes_verified'])

    def test_ordinary_backend_error_after_exclusion_is_not_skipped(self):
        b,_=self.activate('b3.row18.norm_output')
        self.runner.owner.rotary_emb.fail=True
        with self.assertRaisesRegex(RuntimeError,'ROTARY_BACKEND'):
            self.run_sites(0)
        state=b.snapshot()
        self.assertEqual(state['first_failure'],'RuntimeError')
        self.assertEqual((state['joint_excluded'],state['readers']),(1,0))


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

class ClipEvidence(unittest.TestCase):
    def test_actual_boundary_on_opposite_engines(self):
        from tools.service_validation.paired_text_archive import clip_delivery,clip_pair
        from copy import deepcopy
        owners=NS(tp=((7,3),(9,1)),members=(7,3,9,1))
        def receipt(side):
            groups=[]
            for i,team in enumerate(owners.tp):
                n=5 if i==side else 0
                groups.append(dict(engine=i,members=list(team),scheduled=[4101 if n else 19],
                    boundary_reads=int(bool(n)),clip_eligible=n,sites=['k','m'],changed_and_read=bool(n),
                    changed_by_shard=[n*2,n*2],reads_by_shard_and_site=[[n,n],[n,n]]))
            return dict(changed_all_workers=False,waves=[dict(groups=groups)])
        cycles=[]
        for i,program in enumerate(('dcat','dcatpfi-registry')):
            readers=clip_delivery(receipt(i),owners)
            self.assertEqual(readers,sorted(owners.tp[i]))
            cycles.append(dict(program=program,variant='b3.row6.position_clip',eligible_readers=readers))
        clip_pair(cycles,owners)
        bad=deepcopy(cycles)
        bad[1]['eligible_readers']=bad[0]['eligible_readers']
        with self.assertRaisesRegex(ValueError,'CLIP_BOTH_ENGINES'):
            clip_pair(bad,owners)
        for gidx,field,value in ((0,'members',[3,7]),(0,'reads_by_shard_and_site',[[5,5],[5,4]]),
                                 (1,'changed_by_shard',[1,0]),(1,'clip_eligible',1)):
            bad=receipt(0)
            bad['waves'][0]['groups'][gidx][field]=value
            with self.assertRaisesRegex(ValueError,'CLIP_APPLICABILITY'):
                clip_delivery(bad,owners)
