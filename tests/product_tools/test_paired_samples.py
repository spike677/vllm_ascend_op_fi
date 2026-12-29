"""Exercise the field reviewers across both retention limits with two TP teams."""
from copy import deepcopy
from unittest.mock import patch
import unittest

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_catalogue import (
    ALIAS_NAME, CONTRACTS, DESTINATION_NAME, GATE_NAME, MLP_NAME, NONFINITE_NAME,
    ORDER_NAME, RANGE_NAME, SAMPLING_NAME)
from tools.service_validation import paired_cache, paired_head, paired_roles, paired_attention, paired_text
from tools.service_validation.paired_samples import Samples


TAIL='b3.row41.kv_tail_corruption'
NORM='b3.row18.norm_output'


class Teams:
    tp=((6,2),(8,4))
    members=sum(tp,())
    ids=[dict(rank=r,runtime=dict(capacity=32,max_batched_tokens=4096)) for r in members]

    @classmethod
    def verify_identities(cls,ids):
        assert ids==cls.ids


def tally(steps,hits):
    return dict(attempts=steps,consumed=steps,hits=hits,skips=steps-hits,failed=0)


def axis(widths,engine,limit=512):
    kept=[]
    used=0
    for i,n in enumerate(widths):
        if len(kept)>=96 or used+n>limit:
            continue
        used+=n
        kept.append(dict(slots=list(range(n)),requests=[fingerprint((engine,i,s)) for s in range(n)],
                         counts=[1]*n))
    return dict(engine=engine,dummy=0,no_forward=0,omitted=len(widths)-len(kept),steps=kept)


def make(name,lanes):
    c=CONTRACTS[name]
    sites={}
    reports={}
    for e,team in enumerate(Teams.tp):
        widths=lanes[e]
        size=len(widths)
        total=sum(widths)
        for member,rank in enumerate(team):
            a=axis(widths,e,{TAIL:204,ALIAS_NAME:68,NORM:10000}.get(name,512))
            report=dict(replica_axis=a,steps=size,attempts=tally(size,size),pins=1,idle=False,
                        persistent_writes=0,first_failure=None,mode=c.mode,gain=c.gain,missing=0,
                        role=c.role.key,reader=c.role.reader('q4'),readers=total,padding=0,
                        rejected=0,membership_sha256=fingerprint((e,widths)))
            site=dict(rank=rank,dispatch=dict(group=list(team)),site='entry')
            if name in (ALIAS_NAME,TAIL):
                alias=name==ALIAS_NAME
                paths=['l'+str(i) for i in range(30 if alias else 10)]
                sites_count=len(paths)
                pool=dict(conv=[128]) if alias else dict(shape=[128])
                site.update(dispatch=dict(paths=paths),replica=dict(by_site=[pool]*sites_count))
                for s in a['steps']:
                    s['points']=[]
                    for path in paths:
                        decode=[dict(request=k,position=1,physical=i+1 if alias else 128*(i+1)+1,
                                     slot=i,changed=True,read=not alias)
                                for i,k in enumerate(s['requests'])]
                        p=dict(site=path,decode=decode)
                        if not alias:
                            p.update(writer='independent')
                        s['points'].append(p)
                points=[]
                for path in paths:
                    points.append(dict(site=path,attempts=tally(size,0 if alias else size),
                               first_failure=None,membership_sha256=fingerprint((path,e,size)),
                               readers=total,**cache_totals(size,total,alias)))
                report.update(points=points,membership_sha256=fingerprint([p['membership_sha256'] for p in points]),
                              readers=total*sites_count,attempts=tally(size*sites_count,0 if alias else size*sites_count),
                              **cache_totals(size*sites_count,total*sites_count,alias))
            elif name in paired_head.FIELDS:
                part=dict(weight_rows=4,shard=dict(org_vocab_start_index=member*4))
                site.update(ownership=dict(partition=part))
                a.update(sampled=size,outside=0)
                report['persistent_sha256']=[]
                block=dict(member=member,partition=part,joined=size)
                report[paired_head.FIELDS[name]]=block
                if name==ORDER_NAME:
                    block.update(groups=c.gain,partial_dtype='torch.bfloat16',accumulator_dtype='torch.bfloat16',
                                 reverse_received_rows=total,**facts(name,total))
                elif name==RANGE_NAME:
                    block.update(operand_reads=size,partial_skips=0,received_rows=total,accumulator_proven=False,
                                 output_replaced=False,**facts(name,total))
                else:
                    block.update(received_rows=total,changed=total,stage='projection_output',global_column=member*4)
                for s in a['steps']:
                    n=len(s['requests'])
                    indices=list(range(n))
                    s.update(done=[0]*n,lengths=[1]*n,scheduled=s.pop('counts'),positions=[0]*n,
                             valid=indices,selected=indices,facts=facts(name,n))
            elif name==NORM:
                site['dispatch']['paths']=['norm']
                report.update(fused_steps=0,joint_steps=0,points=[dict(site='norm',reads=size,changed_rows=total)])
                for s in a['steps']:
                    n=len(s['requests'])
                    s.update(physical=n,changed_rows=n,changed=n)
            elif name==DESTINATION_NAME:
                site.update(ownership=dict(columns=2),operands=dict(heads=1))
                site['dispatch'].update(width=4,head_dim=2,channel=0,channels=2)
                report.update(skipped={},deliveries={'combine_final':size} if size else {})
                for s in a['steps']:
                    n=len(s['requests'])
                    s.update(first=[0]*n,extent=dict(valid=n,physical=n,padding=0),
                             producer=dict(boundary='_dispatch_qsa',stage='before_gate',plan=True),
                             receipt=dict(physical=n,reader='combine_final',valid=n,valid_rows=n,width=4,
                                heads=1,head_dim=2,selected_heads=1,columns=2,channel=0,channels=2,
                                untouched=6*n,original_written=False,producer_pointer_changed=False,
                                changed_rows=n,changed=n))
            elif name==SAMPLING_NAME:
                report['sampling']=dict(valid=total,eligible=total,greedy=0,discarded=0,changed=total,
                                        mixed=0,operation=c.mode,version=c.version)
                for s in a['steps']:
                    n=len(s['requests'])
                    s.update(valid=list(range(n)),selected=list(range(n)),random=[True]*n,
                             seeds=[fingerprint(0)]*n,positions=[c.gain]*n,used=[0]*n,tokens=[1]*n)
            elif name==GATE_NAME:
                site['dispatch'].update(layout='replicated',gate_up_width=8)
                report['gate']=dict(expected=[total,total],valid=total,changed=total,parts=total,empty=0)
                for s in a['steps']:
                    n=len(s['requests'])
                    s.update(receipt=dict(total=n,physical=n,reader='npu_swiglu',down=True,returned=False,
                             width=4,offset=0,valid=n,pieces=n,changed=n))
            elif name==MLP_NAME:
                for s in a['steps']:
                    n=len(s['requests'])
                    s.update(receipt=dict(first=[0]*n,physical=n,reader='combine',valid=n,selected=n,changed=n))
            else:
                raise AssertionError(name)
            reports[rank]=report
            sites[str(rank)]=site
    return reports,sites


def cache_totals(size,total,alias):
    if alias:
        return dict(phases={},awaiting_read=total,readback=dict(reads=0,writes=total,changed=total))
    return dict(main_writes={'independent':size} if size else {},gbsa={'out':size} if size else {},
                tracked=0,cache=dict(writers=total,changed=total,read_tail=total,
                                     restored_tail=total,changed_features=total))


def facts(name,n):
    if name==ORDER_NAME:
        return dict(baseline_deltas=n,tree_deltas=n,output_deltas=n,order_deltas=0)
    if name==RANGE_NAME:
        return dict(nonfinite=n*4,nan=n*4,positive_inf=0,negative_inf=0,zeros=0,finite_nonzero=0)
    return dict(changed=n)


def review(name,reports,sites,previous=None):
    module=paired_head if name in paired_head.FIELDS else paired_cache if name in (TAIL,ALIAS_NAME) else (
        paired_text if name==NORM else paired_attention if name==DESTINATION_NAME else paired_roles)
    return module.summarize(Teams,Teams.ids,name,reports,previous,sites=sites)


class Limits(unittest.TestCase):
    def test_adjacent_checks_and_following_wave(self):
        for name in (ALIAS_NAME,TAIL,ORDER_NAME,NONFINITE_NAME,RANGE_NAME,GATE_NAME,MLP_NAME,SAMPLING_NAME,
                     DESTINATION_NAME,NORM):
            for n in (1,2,8):
                cap=min(96,{ALIAS_NAME:68,TAIL:204,NORM:10000}.get(name,512)//n)
                previous=None
                with self.subTest(name=name,width=n):
                    for length in (cap-1,cap,cap+1,cap+2,267):
                        reports,sites=make(name,([n]*length,[]))
                        g,idle=review(name,reports,sites,previous)
                        self.assertEqual((g['completed_steps'],g['retained_steps'],g['omitted_total']),
                                         (length,min(cap,length),max(0,length-cap)))
                        self.assertEqual(g['full_replay'],length<=cap)
                        self.assertFalse(idle['changed_and_read'])
                        if name not in (SAMPLING_NAME,ALIAS_NAME):
                            self.assertTrue(g['changed_and_read'])
                        if name==ORDER_NAME:
                            self.assertFalse(g['order_sensitive'] or g['order_and_output_same_call'])
                        previous=reports

    def test_logical_budget_is_per_step_not_per_service(self):
        # The peer is busy. A full budget on the first engine is legal.
        for name in (TAIL,ORDER_NAME):
            for limit in (4096,8192):
                ids=deepcopy(Teams.ids)
                for x in ids:
                    x['runtime']['max_batched_tokens']=limit
                with self.subTest(name=name,limit=limit),patch.object(Teams,'ids',ids):
                    for extra in (0,1):
                        rows,sites=make(name,([1 if name==TAIL else 2],[1]))
                        length=limit-1+extra
                        for rank in Teams.tp[0]:
                            step=rows[rank]['replica_axis']['steps'][0]
                            if name==TAIL:
                                # Prefill is scheduled, but it has no cache decode edge.
                                step['slots'].append(2)
                                step['requests'].append('a'*64)
                                step['counts'].append(length)
                            else:
                                step.update(scheduled=[1,length],lengths=[1,length],positions=[0,length-1])
                        if extra:
                            with self.assertRaisesRegex(ValueError,'SAMPLE_STEP_BUDGET'):
                                review(name,rows,sites)
                        else:
                            a,b=review(name,rows,sites)
                            self.assertEqual((a['scheduled'],b['scheduled']),([1,length],[1]))

    def test_budget_checked_before_layer_or_consumer_selection(self):
        for name in (ALIAS_NAME,TAIL,ORDER_NAME,NONFINITE_NAME,RANGE_NAME,
                     GATE_NAME,MLP_NAME,SAMPLING_NAME,DESTINATION_NAME,NORM):
            with self.subTest(name=name):
                rows,sites=make(name,([2],[]))
                ids=deepcopy(Teams.ids)
                with patch.object(Teams,'ids',ids):
                    for x in ids:
                        x['runtime']['max_batched_tokens']=2
                    self.assertTrue(review(name,rows,sites)[0]['full_replay'])
                    for x in ids:
                        x['runtime']['max_batched_tokens']=1
                    with self.assertRaisesRegex(ValueError,'SAMPLE_STEP_BUDGET'):
                        review(name,rows,sites)
                    ids[-1]['runtime'].pop('max_batched_tokens')
                    with self.assertRaisesRegex(ValueError,'SAMPLE_BUDGET_DRIFT'):
                        review(name,rows,sites)

    def test_mixed_after_a_gap(self):
        for name in (ALIAS_NAME,TAIL,ORDER_NAME,GATE_NAME):
            # Leave one free edge. The next batch cannot fit, the last one can.
            budget={ALIAS_NAME:68,TAIL:204}.get(name,512)
            a,b=divmod(budget-1,8)
            widths=[8]*a+[b]
            before,_=make(name,(widths,[2]))
            rows,sites=make(name,(widths+[8,1],[2,1,2]))
            left,right=review(name,rows,sites,before)
            self.assertEqual((left['schedule_omitted'],left['batches'],right['batches']),(1,[1],[1,2]))
            self.assertTrue(right['full_replay'])

    def test_reject_impossible_or_missing(self):
        for name in (TAIL,ALIAS_NAME,ORDER_NAME,RANGE_NAME,MLP_NAME,NORM,DESTINATION_NAME,GATE_NAME):
            rows,sites=make(name,([8]*98,[2]))
            with self.subTest(name=name):
                for op in ('read','missing','regression','order','failed'):
                    bad=deepcopy(rows)
                    x=bad[6]
                    if op=='read':
                        x['readers']=0
                    if op=='missing':
                        del bad[2]
                    if op=='regression':
                        x['replica_axis']['omitted']-=1
                    if op=='order':
                        x['replica_axis']['steps'][0]['slots'][0]=32
                    if op=='failed':
                        x['attempts']['failed']=1
                    with self.assertRaises(ValueError,msg=op):
                        review(name,bad,sites)

    def test_false_omission_and_rewrite(self):
        def make_axis(widths):
            return dict(steps=len(widths),replica_axis=axis(widths,0))
        rows=make_axis([1,1])
        rows['replica_axis']['steps'].pop()
        rows['replica_axis']['omitted']=1
        with self.assertRaisesRegex(ValueError,'EARLY_OMISSION'):
            Samples(rows,None,32)
        prev=make_axis([1]*96)
        rows=make_axis([1]*99)
        rows['replica_axis']['steps'][0]['counts'][0]=2
        with self.assertRaisesRegex(ValueError,'HISTORY'):
            Samples(rows,prev,32)

class OmittedReaders(unittest.TestCase):
    def test_decode_both_replicas_and_clean(self):
        reports,sites=make(ALIAS_NAME,([8]*12,[2]*11))
        for r in reports.values():
            n=8 if r['replica_axis']['engine']==0 else 2
            step_count=r['steps']
            first=r['replica_axis']['steps'][0]['requests']
            for i,step in enumerate(r['replica_axis']['steps']):
                step['requests']=first[:]
                for p in step['points']:
                    for k,edge in enumerate(p['decode']):
                        edge.update(request=first[k],position=i+1,read=i>0)
            for p in [r,*r['points']]:
                layers=len(p.get('points',[None]))
                p['attempts']=tally(layers*step_count,layers*(step_count-1))
                p['readback']['reads']=layers*(step_count-1)*n
        left,right=review(ALIAS_NAME,reports,sites)
        self.assertEqual(left['reads_by_shard_and_site'][0],[88]*30)
        self.assertFalse(left['full_replay'])
        self.assertTrue(right['full_replay'])
        key=['run','owner',5,ALIAS_NAME]
        proof=dict(prepared_workers=[],applied=[])
        for rank,r in reports.items():
            proof['prepared_workers'].append(dict(rank=rank,binding=key,report=deepcopy(r)))
            proof['applied'].append(dict(rank=rank,final=deepcopy(r),operands=sites[str(rank)]['replica']))
        self.assertEqual(len(paired_text.shutdown_reports(reports,proof,sites,key)),4)
        for change in ('missing','wrong_boot_generation','late_reader','lost_hook'):
            bad=deepcopy(proof)
            if change=='missing':
                bad['applied'].pop()
            if change=='wrong_boot_generation':
                bad['prepared_workers'][-1]['binding'][2]+=1
            if change=='late_reader':
                bad['applied'][-1]['final']['readers']+=1
            if change=='lost_hook':
                bad['applied'][-1]['final']['pins']=0
            with self.assertRaises(ValueError):
                paired_text.shutdown_reports(reports,bad,sites,key)
        # A retained predecessor cannot be discarded to explain an arbitrary mismatch.
        reports[6]['replica_axis']['steps'][1]['points'][0]['decode'][0]['physical']=19
        with self.assertRaisesRegex(ValueError,'STATE_PREDECESSOR'):
            review(ALIAS_NAME,reports,sites)

    def test_row12_owner_per_group_after_saturation(self):
        name=paired_head.VOCAB_NAME
        reports,sites=make(NONFINITE_NAME,([8]*70,[1]*99))
        c=CONTRACTS[name]
        key=['svc','owner',17,name]
        proof=dict(prepared_workers=[],applied=[])
        for rank,r in reports.items():
            site=sites[str(rank)]
            group=site['dispatch']['group']
            own=rank==group[0]
            site['dispatch']['owner']=group[0]
            site['ownership']['local_rows']=[10,11,12] if own else []
            w=dict(local_rows=site['ownership']['local_rows'],sha256=fingerprint(rank),shape=[4,512])
            site.update(operands=dict(weight=w),replica={'rank':rank})
            data=r.pop('nonfinite')
            for step in r['replica_axis']['steps']:
                step['facts']=None
            result=fingerprint(('written',rank))
            patch=dict(gain=c.gain,source=w['sha256'],result=result,changed_codes=1,changed_elements=2,
                       equal_rows=[[0,1],[0,2],[1,2]])
            r.update(role=c.role.key,gain=c.gain,mode=c.mode,reader=c.role.reader('q4'),
                     attempts=tally(r['steps'],int(own)*r['steps']),persistent_writes=int(own),
                     persistent_sha256=[result] if own else [],
                     vocabulary=dict(partition=data['partition'],member=data['member'],joined=r['steps'],
                                     output_rows=r['readers'],rank=rank,owner=group[0],patch=patch if own else None))
            rec=[dict(before_sha256=w['sha256'],restored_sha256=w['sha256'],bytes=3072)] if own else []
            proof['prepared_workers'].append(dict(rank=rank,binding=key,report=r))
            proof['applied'].append(dict(rank=rank,operands=site['replica'],idle_audit=True,restored=True,
                bytes_verified=True,hooks=0,leases=0,owners=0,bindings=0,final=dict(r,physical_recovery=rec)))
        groups=review(name,reports,sites)
        self.assertEqual([g['changed_by_shard'] for g in groups],[[70,0],[99,0]])
        self.assertEqual(len(paired_head.check_recovery(reports,proof,sites,key)),4)
        proof['applied'][2]['final']['physical_recovery']=[]
        with self.assertRaisesRegex(ValueError,'HEAD_UNDO_BYTES'):
            paired_head.check_recovery(reports,proof,sites,key)
        reports[2]['attempts']=tally(70,1)
        with self.assertRaises(ValueError):
            review(name,reports,sites)

    def test_shared_axis_omitted_without_relaxing_reader_checks(self):
        from tools.service_validation.replica_projection_review import check_axis
        data=axis([2]*99,0,10000)
        for s in data['steps']:
            s['shared_fields']={'main':[1,1,1],'index':[1,1,1]}
        totals=dict(main=99,index=99)
        r=dict(steps=99,events=dict(steps=99),replica_axis=data,open_step=False,recovery_required=False,
               physical_reads=dict(totals),valid_rows=dict(main=198,index=198),
               multi_reads=dict(totals),changed_rows=dict(totals),producer_members={'2':99},
               attempts=dict(hits=198))
        def review_axis():
            return check_axis(r,0,{'main','index'},True,{},capacity=32,prefix=True)
        self.assertEqual(review_axis()[1]['omitted'],3)
        r['physical_reads']['index']-=1
        with self.assertRaisesRegex(ValueError,'DP_QUERY_READS'):
            review_axis()
        r['physical_reads']['index']+=1
        data['steps'][0]['shared_fields']['main'][2]=2
        with self.assertRaisesRegex(ValueError,'DP_QUERY_SHARED_FIELDS'):
            review_axis()

    def test_cdf_holes_match_distinct_responses(self):
        sample=dict(schedule_omitted=2,sampled=[(3,0,[7,9],True),(3,0,[7,9],True)],
                    token_positions=[[1,3],[1,3]])
        rows=[dict(index=i,response=dict(choices=[dict(token_ids=[7,8,9,10])],prompt_token_ids=[6,2],
              usage=dict(prompt_tokens_details=dict(cached_tokens=0)))) for i in range(2)]
        paired_roles.compare_deliveries([sample],rows)
        rows[1]['response']['choices'][0]['token_ids'][2]=123
        with self.assertRaisesRegex(ValueError,'CDF_DELIVERY'):
            paired_roles.compare_deliveries([sample],rows)
