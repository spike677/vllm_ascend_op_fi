"""Replica proof negatives on the reviewed one-API, two-engine topologies."""
from copy import deepcopy
from hashlib import sha256
import unittest

from fault_injection.b3.service_snapshot_ownership import Owners
from fault_injection.b3.service_expert_ownership import Placement


def digest(x):
    return sha256(str(x).encode()).hexdigest()


def group(width):
    # Non-contiguous labels and independent EP slot order. Worker 0 occurs twice.
    tp={0:list(range(width*5,0,-5)),1:list(range(1,width*5,5))}
    members=tp[0]+tp[1]
    ep=members[::-1]
    boots={k:'boot'+str(k) for k in members}
    census=dict(run='instance',api_count=1,apis=[0],phase='startup',lb='internal',
                tp=tp,ep=ep,width=width,boots=boots)
    ids=[]
    for e in (0,1):
        for i,r in enumerate(tp[e]):
            pair=[tp[0][i],tp[1][i]]
            local=dict(engine=e,rank=r,tp=list(tp[e]),dp=pair,ep=ep,run='instance',worker_rank=i,
                       world=sorted(members))
            ids.append(dict(rank=r,replica=local,boot=boots[r],tp=list(tp[e]),ep=ep))
    return census,ids


def record(width):
    owners=Owners.bind(*group(width))
    stamp=dict(action='enable',service='instance',owner='exclusive',generation=3)
    dispatch=dict(readers=[dict(weight='main',index_weight='index')])
    sites,held,applied,clean=[],[],[],[]
    for index,(r,b) in enumerate(zip(owners.members,owners.boots,strict=True)):
        e,shard=divmod(index,width)
        witness='w'+str(r)
        path='projection'
        site=dict(rank=r,tp=list(owners.tp[e]),ticket=digest(r),site=path,witness=witness,
                  dispatch=deepcopy(dispatch),ownership=[dict(layer=4,main=[2*shard,2*shard+2])])
        common=dict(stamp,synchronized=True,boot=b,ok=True,operation='opening',name='projection',
                    site=path,witness=witness,engine=e,rank=r)
        before={}
        after={}
        for role,code in (('main',str(shard)),('index','replicated')):
            for suffix in ('weight_scale','weight_scale_fp32'):
                key=role+'.'+suffix
                before[key]=dict(nbytes=24,sha256=digest((suffix,code)))
                after[key]=dict(elements=6,sha256=digest((suffix,code,1)))
        undo=dict(scope=site['ticket'],before=before)
        proof=[dict(bytes=v['nbytes'],field=k,byte_equal=True,before_sha256=v['sha256'],
                    restored_sha256=v['sha256']) for k,v in before.items()]
        sites.append(site)
        held.append(dict(common,stage='drained',undo=undo,unmodified=digest(before)))
        applied.append(dict(common,stage='applied',written=dict(scope=site['ticket'],modified=after)))
        clean.append(dict(common,action='disable',stage='applied',scope=site['ticket'],
                          operation='cleaning',physical_recovery=proof,binding=None,idle_audit=True,
                          bytes_verified=True,restored=True,operands=digest(before),
                          bindings=0,hooks=0,owners=0,leases=0))
    return owners,stamp,sites,held,applied,clean


class Copies(unittest.TestCase):
    def test_verified_tp_columns_and_full_copies(self):
        for w in (1,2,8):
            owners,stamp,sites,held,applied,clean=record(w)
            for stage,rows in (('drained',held),('applied',applied)):
                owners.phase(rows,stage=stage,operation='opening',stamp=stamp)
                report=owners.linear(sites,rows,'weight_scale',stage=stage)
                self.assertEqual((report['replicated'],report['tp_columns']),(2,2*w))
            owners.clean(held,clean)

    def test_reject_unknown_boot_and_member_substitution(self):
        for key in ('dp','tp','ep','boot','api','rank','width','world','label','bool'):
            c,ids=group(8)
            if key in ('dp','tp','ep','world'):
                ids[-1]['replica'][key]=ids[-1]['replica'][key][::-1]
            elif key=='label':
                ids[-1]['replica']['worker_rank']=ids[-2]['replica']['worker_rank']
            elif key=='bool':
                ids[-1]['replica']['worker_rank']=True
            elif key=='boot':
                ids[-1]['boot']=ids[0]['boot']
            elif key=='api':
                c.update(apis=[0,1],api_count=2)
            elif key=='rank':
                ids[-1]['rank']=ids[1]['rank']
            else:
                c['width']=4
            with self.assertRaises(ValueError):
                Owners.bind(c,ids)

    def test_rejection_and_missing_reply(self):
        owners,stamp,_,held,_,_=record(8)
        for bad in (held[:-1],held[::-1],held[:-1]+held[:1],
                    *(held[:-1]+[dict(held[-1],**k)] for k in
                      [dict(operation='old'),dict(engine=0),dict(boot='foreign'),dict(owner='wrong'),
                       dict(generation=2),dict(ok=False),dict(synchronized=False),dict(stage='applied')])):
            with self.assertRaises(ValueError):
                owners.phase(bad,stage='drained',operation='opening',stamp=stamp)

    def test_same_slice_different_engine_and_changed_derived(self):
        for w in (1,2,8):
            for target in ('main.weight_scale','index.weight_scale_fp32'):
                for stage,field in (('drained','before'),('applied','modified')):
                    owners,_,sites,held,applied,_=record(w)
                    rows=applied if field=='modified' else held
                    proof=rows[-1]['written' if field=='modified' else 'undo'][field]
                    proof[target]['sha256']=digest('drift')
                    with self.assertRaisesRegex(ValueError,'COPY_MISMATCH'):
                        owners.linear(sites,rows,'weight_scale',stage=stage)

    def test_clean_needs_every_field_and_owner(self):
        for fault in ('copy','alias','lost','scope','hook','foreign','failed','leak'):
            owners,_,_,held,_,clean=record(8)
            r=clean[-1]
            p=r['physical_recovery']
            if fault=='copy':
                p[-1]['restored_sha256']=digest('wrong')
            elif fault=='alias':
                p[-1]=p[0]
            elif fault=='lost':
                p.pop()
            elif fault=='scope':
                r['scope']=clean[0]['scope']
            elif fault=='hook':
                r['hooks']=1
            elif fault=='foreign':
                r['service']='other port'
            elif fault=='failed':
                r['restored']=False
            else:
                r['operands']='stale'
            with self.assertRaises(ValueError):
                owners.clean(held,clean)

    def test_ep_order_and_redundancy(self):
        owners=Owners.bind(*group(2))
        ep=owners.ep
        observations=[dict(epoch='epoch',ep=ep,rank=rank,mapping=[0 if j==i else -1
                      for j in range(4)],slots=1) for i,rank in enumerate(ep)]
        placement=Placement.verify(epoch='epoch',members=ep,observations=observations,
            placements={r:[i] for i,r in enumerate(ep)},physical_to_logical=[0,1,2,1],experts=3)
        rows=[dict(placement=placement.identity,rank=r,
                   digests=[digest(placement.physical_to_logical[ep.index(r)])]) for r in owners.members]
        owners.routes(placement,rows)
        with self.assertRaises(ValueError):
            owners.routes(placement,rows[::-1])
        rows[0]['digests'][0]=digest('replica drift')
        with self.assertRaisesRegex(ValueError,'COPY_DRIFT'):
            owners.routes(placement,rows)


    def test_sites_match_the_independent_placement(self):
        for width in (1,2,8):
            owners=Owners.bind(*group(width))
            n=len(owners.ep)
            slots=[[k+n,k] for k in range(n)]
            plan=dict(service=owners.service,epoch='v1',ep=owners.ep,
                      logical_count=n*2,physical_to_logical=list(range(n*2)),slots=slots)
            sites=[]
            for index,(r,b) in enumerate(zip(owners.members,owners.boots,strict=True)):
                shard=slots[owners.ep.index(r)]
                mapping=[shard.index(k) if k in shard else -1 for k in range(n*2)]
                obs=dict(epoch='v1',rank=r,boot=b,ep=list(owners.ep),slots=2,mapping=mapping,
                         layout='whole_expert',split_intermediate=False)
                sites.append(dict(rank=r,ownership=obs,tp=owners.tp[index//width],
                                  dispatch=dict(experts=n*2,placement=deepcopy(plan))))
            expected=Placement.verify(epoch='v1',members=owners.ep,experts=2*n,
                observations=[s['ownership'] for s in sites[::-1]],
                placements=dict(zip(owners.ep,slots)),physical_to_logical=range(2*n))
            for site in sites:
                site['ownership']['placement']=expected.identity
            checked=owners.expert_placement(sites)
            self.assertEqual(checked.slots,tuple(map(tuple,slots)))
            for key,bad in [('epoch','old'),('boot',owners.boots[0]),('placement','other'),('slots',3),
                            ('split_intermediate',True),('layout','partial'),
                            ('mapping',[1 if x==0 else 0 if x==1 else x for x in mapping])]:
                unsafe=deepcopy(sites)
                unsafe[-1]['ownership'][key]=bad
                with self.assertRaises(ValueError):
                    owners.expert_placement(unsafe)
            sites[-1]['dispatch']['placement']['slots'][0].reverse()
            with self.assertRaises(ValueError):
                owners.expert_placement(sites)


class GatherReceipts(unittest.TestCase):
    def setUp(self):
        from fault_injection.b3.environment import fingerprint
        from fault_injection.b3.service_expert_join import summarize
        self.table=Placement.contiguous(epoch='boot',members=(7,4),experts=2)
        self.run_join=lambda v:summarize(v,self.table,(7,4),k=1)
        parts=[digest(i) for i in (7,4)]
        self.reports=[]
        for rank in range(2):
            # The second engine sends only a dummy row but owns the expert
            # chosen at client position zero. The two padding slots are real
            # physical rows and must not be counted as client consumption.
            length=1 if rank else 2
            frame=dict(runner='vllm.v1.worker.gpu.model_runner',profile=False,dummy=bool(rank),
                       total=length,counts=[length],requests=['r'])
            record=dict(frame=frame,part=parts[rank],parts=parts[:],returned=length,extent=2,
                        step=1,calls=['w13','w2','combine','reduce_scatter'],
                        ids=[[1],[0],[1],[0]],expanded=[0,0,-1,1],sizes=[2],
                        order=fingerprint(((1-rank,0),(3-rank,0))),
                        bad_scores=[2],bad_input=[2,3],bad_prob=[],bad_output=[0] if rank else [])
            self.reports.append(dict(pending_join=True,placement=self.table.identity,steps=1,
                                completed_steps=1,records=[record],first_failure=None,open_step=False))

    def test_remote_consumer_and_dummy_nan(self):
        a,b=self.run_join(self.reports)
        self.assertEqual([a['active_pairs'],b['active_pairs']],[1,1])
        self.assertEqual([a['remote_to_idle'],b['remote_to_idle']],[0,1])
        self.assertEqual(b['from_peer'],1)
        self.assertEqual(b['nonbusiness_exceptions']['bad_output'],1)
        self.assertEqual(b['experts_seen'],[1])
        self.reports[0]['records'][0]['frame']['dummy']=True
        self.assertFalse(any(r['active_pairs'] for r in self.run_join(self.reports)))

    def test_join_refuses_lost_progress_or_changed_rows(self):
        for key,value in [('bad_input',[0]),('bad_scores',[1,2]),('bad_prob',[1]),
                          ('bad_output',[1]),('step',2),('order',digest('wrong')),
                          ('parts',[digest(4),digest(7)]),('sizes',[1]),
                          ('returned',2),('calls',['w13','w2']),('expanded',[0,0,0,0])]:
            rows=deepcopy(self.reports)
            rows[1]['records'][0][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):
                self.run_join(rows)
        with self.assertRaises(ValueError):
            self.run_join(self.reports[:1])

    def test_observation_refusal_does_not_repeat_call(self):
        from dcatpfi_tools.service_ep_scale import ExpertScaleSession
        import threading
        obj=object.__new__(ExpertScaleSession)
        obj.first_failure=None
        obj.failures=0
        obj.thread=threading.get_ident()
        calls=[]
        def refuse(*args):
            raise ValueError('not a verified reader')
        for i in range(2):
            obj.observe(refuse,calls.append,i)
        self.assertEqual(calls,[0,1])
        self.assertEqual(obj.failures,1)
        self.assertIn('not a verified reader',obj.first_failure)
