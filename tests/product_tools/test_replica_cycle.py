"""Two-phase coordinator receipt counterexamples without a running service."""
from dataclasses import replace
from threading import get_ident
from types import SimpleNamespace as NS
import unittest

import torch

from dcatpfi_tools.service_transition_evidence import Transition
from fault_injection.b3.service_catalogue import OVERFLOW_NAME,CONTRACTS
from fault_injection.b3.service_moe_call import Forward
from replica_cycle import cycle
from replica_routes import routed, overflow_reference
from test_replica_routes import Q,V,domain,reports


def sample(tp,action='disable',outcome='applied'):
    ranks=tp[0]+tp[1]
    ctx=Transition('service',5,'owner',ranks,True,True,False,action)
    census=dict(run=ctx.service,apis=[0],async_scheduling=True,prefix=True,
                tp=dict(enumerate(tp)),ep=ranks[::-1],boots={i:f'worker{i}' for i in ranks})
    engines={0:'alpha',1:'beta'}
    token=dict(ctx.stamp(),operation='switch')
    trace=dict(ingress=dict(token,api=0,closed=True,sequence=1,streams=0,submissions=0,
                            accepted=0,pending_outputs=0))
    for n,stage in enumerate(('reserve','drained',outcome,'release_ready','resume','verified')):
        phase=[]
        for i,group in enumerate(tp):
            event=dict(token,stage=stage,engine=i,ok=True,tp=group,ep=census['ep'],boot=engines[i],
                       send=4*n+2+i,reply=4*n+5-i,ticket=f't{i}',epoch_intact=True,
                       paused=stage in ('drained',outcome,'release_ready'),requests=0,waiting=0,
                       running=0,streaming=0,batch_queue=0,async_results=0,pending_submissions=0,
                       active_sequences=0,cache_readers=0,admission_closed=True,has_work=False,
                       scheduler_owned=stage not in ('resume','verified'),exclusive_control=True)
            if stage=='reserve':
                event.update(pending_operation=False,collectives=0)
            if stage in ('drained',outcome):
                workers=[]
                for rank in group:
                    item=dict(token,rank=rank,ok=True,stage=stage,engine=i,boot=census['boots'][rank],
                              active_readers=0,pending_streams=0,pending_outputs=0,
                              synchronized=True,async_scheduling=True)
                    if stage=='drained':
                        item.update(ready=True)
                    elif stage=='no_write':
                        item.update(prior_state_intact=True,no_write_proven=True)
                    elif stage=='applied' and action=='enable':
                        item.update(binding_verified=True,armed=True)
                    else:
                        item.update(bytes_verified=True,restored=True,idle_audit=True,
                                    leases=0,bindings=0,owners=0,hooks=0)
                    if stage not in ('drained','no_write'):
                        item.update(local_cache_isolated=True)
                    workers.append(item)
                event.update(mode='wait',pause_acquired=True,wait_complete=True,workers=workers[::-1])
                if stage not in ('drained','no_write'):
                    event.update(prefix_reset=dict(success=True,reset_external=False,
                                 reset_running_requests=False,reusable_old_blocks=0,live_old_readers=0))
            if stage=='release_ready':
                event.update(cache_checked=True,ready_to_release=True,same_binding_state=True)
            if stage=='resume':
                event.update(attempts=1,peer_completed=True)
            if stage=='verified':
                event.update(healthy=True,owner_released=True,binding_expected=True,audit_matches=True)
            phase.append(event)
        trace[stage]=phase[::-1]
    trace['reopen']=dict(token,sequence=26,api=0,verified_both=True)
    return ctx,census,engines,trace


def remote_case(tp,include_dummy=False):
    experts,topk=(256,8) if tp==Q else (384,6)
    remote=experts//2
    winners=[(remote,)+tuple(range(1+i*topk,1+i*topk+topk-1)) for i in range(2)]
    # A second engine has no business requests. The counterfactual adds its
    # non-request rows to the scheduler inputs to exhibit the selection error.
    if include_dummy:
        winners.extend([(0,)+tuple(range(50+i*topk,50+i*topk+topk-1)) for i in range(2)])
    s=domain(tp,[2,2 if include_dummy else 0],'MC2')
    s=replace(s,ep=tp[0]+tp[1])
    mapping=tuple(range(experts))
    rows,_,destinations=reports(s,winners,mapping,reverse=True)
    owners={i:s.ep[i*len(s.ep)//experts] for i in mapping}
    for item in destinations:
        item['rank']=owners[item['expert']]
    plan=routed(s,rows,mapping,topk=topk,shared=1)
    weights=torch.ones(len(winners),topk+1)
    out,metrics=overflow_reference(s,plan,owners,destinations,weights)
    return dict(target=metrics['expert'],assigned=metrics['assigned'],owner=owners[metrics['expert']],
                source_rows=sum(o.engine==0 for o in s.origins),
                local_business=sum(o.engine==1 for o in s.origins),
                changed=(weights!=out).nonzero().tolist(),consumption_proven=False)


class Cycle(unittest.TestCase):
    def test_all_receipts_are_required(self):
        for tp in (Q,V):
            for action,terminal in [('enable','applied'),('enable','no_write'),
                                    ('enable','rolled_back'),('disable','applied')]:
                args=sample(tp,action,terminal)
                out=cycle(*args,outcome=terminal)
                self.assertFalse(out['resume_allowed'] or out['qualification_granted'])
                args[3][terminal][0]['workers'].pop()
                with self.assertRaisesRegex(ValueError,'INCOMPLETE_RANKS'):cycle(*args,outcome=terminal)

    def test_waiting_and_other_asymmetry(self):
        changes=[('reserve','collectives',1),('reserve','pending_operation',True),
                 ('reserve','scheduler_owned',False),('reserve','ok',False),
                 ('drained','waiting',1),('drained','running',1),('drained','requests',1),
                 ('drained','batch_queue',1),('drained','streaming',1),('applied','async_results',1),
                 ('applied','cache_readers',1),('applied','pending_submissions',1),
                 ('release_ready','ready_to_release',False),('release_ready','paused',False),
                 ('resume','attempts',2),('resume','peer_completed',False),('resume','ticket','external'),
                 ('verified','audit_matches',False),('verified','owner_released',False)]
        for tp in (Q,V):
            for stage,key,bad in changes:
                args=sample(tp)
                args[3][stage][0][key]=bad
                with self.subTest(stage=stage,key=key),self.assertRaises(ValueError):
                    cycle(*args,outcome='applied')
            for phase in ('reserve','drained','applied','release_ready','resume','verified'):
                for field,value in [('epoch_intact',False),('ep',()),('boot','stale'),
                                    ('operation','other'),('owner','other'),('generation',6)]:
                    args=sample(tp)
                    args[3][phase][0][field]=value
                    with self.subTest(phase=phase,field=field),self.assertRaises(ValueError):
                        cycle(*args,outcome='applied')

    def test_replay_requires_intact_operation(self):
        for tp in (Q,V):
            args=sample(tp)
            args[3]['reopen']['generation']+=1
            with self.assertRaisesRegex(ValueError,'EARLY_REOPEN'):
                cycle(*args,outcome='applied')
            args=sample(tp)
            args[3]['drained'][1]['workers'][0]['operation']='other'
            with self.assertRaisesRegex(ValueError,'STALE_WORKER'):
                cycle(*args,outcome='applied')
            args=sample(tp)
            args[1]['ep']=tp[0]+tp[0]
            with self.assertRaisesRegex(ValueError,'EP_MEMBERS'):
                cycle(*args,outcome='applied')
            for stage in ('reserve','release_ready','resume','verified'):
                args=sample(tp)
                args[3][stage][0]['admission_closed']=False
                with self.assertRaisesRegex(ValueError,'FOREIGN_OR_LOST'):
                    cycle(*args,outcome='applied')

    def test_no_serial_wait_or_single_retry(self):
        for phase in ('drained','resume'):
            args=sample(V)
            b,a=args[3][phase]
            # Reply from engine 0 before engine 1 is even submitted.
            start=a['send']
            a['reply'],b['send'],b['reply']=start+1,start+2,start+3
            with self.assertRaisesRegex(ValueError,'SEQUENTIAL'):cycle(*args,outcome='applied')
            args=sample(V)
            args[3][phase].pop()
            with self.assertRaisesRegex(ValueError,'INCOMPLETE'):cycle(*args,outcome='applied')

    def test_closed_until_both_and_cache_isolated(self):
        args=sample(Q)
        args[3]['applied'][0]['prefix_reset']['live_old_readers']=1
        with self.assertRaisesRegex(ValueError,'PREFIX_RESET'):cycle(*args,outcome='applied')
        args=sample(Q)
        args[3]['reopen']['sequence']=22
        with self.assertRaisesRegex(ValueError,'EARLY_REOPEN'):cycle(*args,outcome='applied')
        args=sample(Q)
        args[3]['ingress']['streams']=1
        with self.assertRaisesRegex(ValueError,'INGRESS_DRAIN'):cycle(*args,outcome='applied')

    def test_no_local_frame_is_not_no_remote_contribution(self):
        for tp,target in [(Q,128),(V,192)]:
            record=remote_case(tp)
            self.assertEqual((record['local_business'],record['owner'],record['target']),(0,tp[1][0],target))
            self.assertEqual(record['changed'],[[0,0]])
            self.assertEqual(remote_case(tp,True)['target'],0)
            live=NS(spec=CONTRACTS[OVERFLOW_NAME],thread=get_ident(),frame=None,pending=None)
            adapter=Forward(live)
            self.assertFalse(adapter.in_step())
            self.assertEqual(adapter.forward(lambda:'base'),'base')
            self.assertEqual(adapter.combine(lambda:'base'),'base')

class ActiveMasks(unittest.TestCase):
    def test_mask_has_no_power_to_create_origins(self):
        from replica_routes import mc2_source_rows
        for tp,model,runner in ((Q,'q4','v2'),(V,'v41','v1')):
            d=domain(tp,[2,0],'MC2')
            args=dict(model=model,runner=runner,prepared=[None,None],global_bs=0,
                      runner_padding=[True,True] if tp==Q else None,
                      dispatch_mask=[True,True],combine_mask=[True,True])
            record=mc2_source_rows(d,**args)
            self.assertEqual(record['origins'],())
            self.assertEqual(record['active_nonbusiness'],(0,1))
            self.assertFalse(record['remote_contributions_known'])
            with self.assertRaisesRegex(ValueError,'MC2_MASK'):
                mc2_source_rows(d,**dict(args,combine_mask=[False,True]))
            with self.assertRaisesRegex(ValueError,'MC2_UNEXPECTED_MASK'):
                mc2_source_rows(d,**dict(args,global_bs=32))
            with self.assertRaisesRegex(ValueError,'MC2_STACK'):
                mc2_source_rows(replace(d,dispatch='FusedMC2'),**args)
            args.update(prepared=[d.origins[0],None],runner_padding=[False,True] if tp==Q else None)
            args.update(dispatch_mask=[False,True],combine_mask=[False,True])
            with self.assertRaisesRegex(ValueError,'MC2_INACTIVE_BUSINESS'):mc2_source_rows(d,**args)
            args.update(dispatch_mask=None,combine_mask=None,global_bs=32)
            self.assertEqual(mc2_source_rows(d,**args)['origins'],d.origins[:1])
            if tp==Q:
                with self.assertRaisesRegex(ValueError,'MC2_UNPROVEN_SOURCE'):
                    mc2_source_rows(d,**dict(args,runner_padding=[True,True]))
