"""Join completed, non-SP AllGather steps without any forward-time RPC."""
from collections import Counter

import torch

from .environment import fingerprint
from .quant_squeeze import Span
from .service_dispatch_ops import checked_dispatch
from .service_expert_ownership import join_gather, natural
from .service_projection import require


def read_link(record):
    """Bind the physical operand checks to one specific dispatch and return."""
    return fingerprint({k:v for k,v in record.items() if k!='read_link'})


def valid_rows(frame):
    """Return the scheduled business prefix before runner and DP padding."""
    counts=frame.get('counts')
    n=frame.get('total')
    require(type(frame.get('dummy')) is bool and natural(n) and n>0 and
            isinstance(counts,(list,tuple)) and counts and
            all(natural(c) and c>0 for c in counts),'EP_SCHEDULE')
    scheduled=sum(counts)
    if 'runner_extent' not in frame:
        # A historical frame cannot supply evidence for additional rows.
        require(scheduled==n,'EP_SCHEDULE')
    else:
        proof=frame['runner_extent']
        require(type(proof) is dict and frame.get('runner')=='vllm.v1.worker.gpu.model_runner'
                and frame.get('profile') is False and
                all(natural(proof.get(k)) for k in ('valid','physical','padding','tp_width')),
                'EP_RUNNER_PADDING')
        width=proof['tp_width']
        require(width>1 and proof.get('mask')=='valid_prefix'
                and proof['valid']==scheduled<n==proof['physical']
                and proof['padding']==n-scheduled and n==((scheduled+width-1)//width)*width,
                'EP_RUNNER_PADDING')
    return 0 if frame['dummy'] else scheduled


def roster(records,group,extent):
    require(natural(extent) and extent>0 and
            max((r['frame']['total'] for r in records),default=0)==extent,'EP_SOURCE_WIDTH')
    sources=[]
    spans=[]
    for engine,(rank,r) in enumerate(zip(group,records,strict=True)):
        f=r['frame']
        n=f['total']
        active=valid_rows(f)
        require(f['runner']=='vllm.v1.worker.gpu.model_runner' and f['profile'] is False
                and natural(r['returned']) and r['returned']==n<=extent
                and len(f['requests'])==len(f['counts'])==len(set(f['requests'])),'EP_SCHEDULE')
        if active:
            start=engine*extent
            for request,size in zip(f['requests'],f['counts'],strict=True):
                spans.append(Span(str(rank)+'/'+request,start,start+size))
                start+=size
        sources.extend((engine,i) if i<active else None for i in range(extent))
    return sources,spans


def column_binding(identity):
    group=identity['replica']
    return fingerprint([group['run'],identity['boot'],identity['rank'],
                        group['dp'],group['tp'],group['ep'],group['world'],
                        group['worker_rank'],identity['capacity']])


class GatherColumns:
    """Bind one non-SP AllGather dispatch to the service census.

    Workers are enumerated by engine then TP position, never by EP slot.
    Both TP peers carry a copy of each source request. Each DP column
    transfers its own two frame records, including local runner slots.
    No inference from rank numbering, route counts or tensor lengths.
    """
    def __init__(self, owners, identities):
        from .service_snapshot_ownership import Owners
        require(isinstance(owners, Owners) and len(owners.tp)==2
                and len(owners.tp[0])==len(owners.tp[1])==2
                and len(identities)==len(owners.members)==len(set(owners.members))==4
                and len(owners.ep)==4 and set(owners.ep)==set(owners.members)
                and len(owners.boots)==len(set(owners.boots))==4 and owners.service,
                'EP_COLUMN_GROUP')
        self.members=owners.members
        self.ep=owners.ep
        self.tp_width=len(owners.tp[0])
        self.engine={}
        self.column={}
        self.capacity={}
        self.binding={}
        owners.verify_identities(identities)
        for rank,identity in zip(self.members,identities,strict=True):
            group=identity['replica']
            dp=group['engine']
            column=tuple(group['dp'])
            cap=identity['capacity']
            require(identity['profile']==group['profile']=='q4' and natural(cap) and cap>0
                    and natural(identity['runtime']['capacity'])
                    and identity['runtime']['capacity']==cap, 'EP_COLUMN_BINDING')
            self.engine[rank]=dp
            self.capacity[rank]=cap
            self.column[rank]=column
            self.binding[rank]=column_binding(identity)
        require(len(set(self.capacity.values()))==1, 'EP_COLUMN_CAPACITY')

    def sources(self, records, group):
        require(tuple(group)==self.members and len(records)==len(group), 'EP_COLUMN_MEMBERS')
        by_rank=dict(zip(group,records,strict=True))
        sources={}
        requests=set()
        frames={}
        for r,rec in by_rank.items():
            dp=self.engine[r]
            peers=[by_rank[p] for p in self.column[r]]
            require(rec['column_binding']==self.binding[r]
                    and rec['parts']==[p['part'] for p in peers], 'EP_COLUMN_TRANSFER')
            frame=rec['frame']
            valid_rows(frame)
            if 'runner_extent' in frame:
                require(frame['runner_extent']['tp_width']==self.tp_width,'EP_COLUMN_TP_DRIFT')
            slots=frame['slots']
            keys=frame['requests']
            require(rec['returned']==frame['total'] and len(slots)==len(set(slots))==(0 if frame['dummy'] else len(keys))
                    and all(natural(s) and s<self.capacity[r] for s in slots)
                    and all(isinstance(key,str) and len(key)==64 for key in keys),
                    'EP_COLUMN_SLOT')
            schedule=fingerprint([frame['dummy'],frame['total'],frame['counts'],keys,
                                  frame['runner'],frame['profile'],frame.get('runner_extent')])
            if dp in sources:
                require(schedule==sources[dp][0] and (frame['dummy'] or
                        rec['part']==sources[dp][1]['part']), 'EP_COLUMN_TP_DRIFT')
            else:
                if not frame['dummy']:
                    require(requests.isdisjoint(keys), 'EP_COLUMN_DUPLICATE_REQUEST')
                    requests.update(keys)
                sources[dp]=(schedule,rec)
            frames[r]=fingerprint([p['frame'] for p in peers])
        return [sources[i][1] for i in range(2)], self.column[group[0]], frames


def source_records(records,group,columns):
    if columns is not None:
        return columns.sources(records,group)
    require(len(records)==len(group)==2, 'EP_SOURCE_PAIR')
    digest=fingerprint([r['frame'] for r in records])
    return records,group,{r:digest for r in group}


def joined_step(records,placement,group,seq,*,k,columns=None):
    inputs,column,_=source_records(records,group,columns)
    extent=records[0]['extent']
    require(natural(extent) and extent>0 and len(records)==len(group) and
            len(set(group))==len(group) and set(placement.members)==set(group)
            and (columns is None or placement.members==columns.ep)
            and max(r['returned'] for r in records)==extent,'EP_EXTENT')
    parts=[r['part'] for r in records]
    require(all(type(p) is str and len(p)==64 for p in parts)
            and all((columns is not None or r['parts']==parts) and r['extent']==extent and r['step']==seq
                    and r['calls']==['w13','w2','combine','reduce_scatter'] for r in records),
            'EP_SOURCE_JOIN')
    origins,spans=roster(inputs,column,extent)
    active={i for i,x in enumerate(origins) if x is not None}
    engines=columns.engine if columns is not None else {r:i for i,r in enumerate(group)}
    by_rank={}
    seen={}
    ignored={}
    for member,r in zip(group,records,strict=True):
        slots=placement.slots[placement.members.index(member)]
        require(len(r['ids'])==len(origins) and len(r['sizes'])==len(slots)
                and all(len(row)==k for row in r['ids']),'EP_SELECTOR_ROWS')
        ids=torch.tensor(r['ids'])
        plan=checked_dispatch(ids,ids,torch.tensor(r['expanded']),torch.tensor(r['sizes']),
                              spans or [Span('physical',0,len(origins))],
                              experts=len(placement.physical_to_logical),local_start=slots[0])
        require(fingerprint(plan.local_order)==r['order'] and plan.logical==tuple(map(tuple,records[0]['ids'])),
                'EP_ORDER_CHANGE')
        counts={}
        for key in ('bad_scores','bad_prob','bad_input','bad_output'):
            length=r['returned'] if key=='bad_output' else len(origins)
            rows=r[key]
            require(type(rows) is list and all(natural(i) and i<length for i in rows)
                    and rows==sorted(set(rows)),'EP_FAILURE_LIST')
            offset=engines[member]*extent if key=='bad_output' else 0
            require(active.isdisjoint(i+offset for i in rows),'EP_INVALID_BUSINESS_'+key)
            counts[key]=len(rows)
        ignored[member]=counts
        by_rank[member]=plan
        seen[member]=sorted({plan.logical[i][j] for i,j in plan.local_order if i in active})
    result=join_gather(placement,[(r,by_rank[r]) for r in placement.members],
                       origins=origins,engines=engines) if spans else dict(
                           total=0,counts=[],remote_to_idle=0,across_engines=0,
                           order_sha256=fingerprint([]),placement=placement.identity)
    require(result['total']==len(active)*k,'EP_EFFECTIVE_ROWS')
    return dict(result,step=seq,origins=len(active),ignored=ignored,seen=seen,
                scheduled=[valid_rows(r['frame']) for r in inputs])


def summarize(reports,placement,group,*,k,columns=None):
    if columns is None:
        require(len(group)==2, 'EP_SUMMARY_MEMBERS')
    else:
        require(tuple(group)==columns.members and placement.members==columns.ep, 'EP_SUMMARY_MEMBERS')
    require(len(reports)==len(group),'EP_INCOMPLETE')
    if any('stream' in r for r in reports):
        return stream_join(reports,placement,group,k,
                lambda selected:summarize(selected,placement,group,k=k,columns=columns),columns=columns)
    n=reports[0]['steps']
    require(natural(n) and
            all(r['pending_join'] is True and r['placement']==placement.identity
                and r['first_failure'] is None and not r['open_step']
                and n==r['steps']==r['completed_steps']==len(r['records'])
                for r in reports),'EP_INCOMPLETE')
    facts=[joined_step(rows,placement,group,i,k=k,columns=columns)
           for i,rows in enumerate(zip(*(r['records'] for r in reports),strict=True),1)]
    result=[]
    for index,(r,member) in enumerate(zip(reports,group,strict=True)):
        source=index if columns is None else columns.engine[member]
        routed=[sum(c for _,d,c in item['counts'] if d==member) for item in facts]
        traffic=Counter()
        for step in facts:
            traffic.update({s:c for s,d,c in step['counts'] if d==member})
        ignored=sum((Counter(item['ignored'][member]) for item in facts),Counter())
        hits=sum(c>0 for c in routed)
        result.append(dict(r,pending_join=False,attempts=dict(attempts=n,hits=hits,
            consumed=hits,skips=n-hits,failed=0),readers=2*hits,
            active_pairs=sum(routed),per_engine=dict(traffic),from_peer=sum(routed)-traffic[source],
            remote_to_idle=sum(c for c,f in zip(routed,facts) if not f['scheduled'][source]),
            nonbusiness_exceptions=dict(ignored),active_steps=[f['step'] for c,f in zip(routed,facts) if c],
            experts_seen=sorted({a for f in facts for a in f['seen'][member]}),
            orders_sha256=fingerprint([f['order_sha256']for f in facts])))
    return result


def packets(reports,placement,group,*,k,epoch,mode,columns=None):
    """Reconcile transient changes with both producers and the signed inverse.

    A dispatch alone, a dormant local rank or a matching number of slots
    is insufficient. Reconstruct the exact eligible destinations at the
    controller from the source intervals and each rank's actual order.
    """
    from .service_projection_grouped import RoutedRows
    from .service_expert_packets import RoutedBatch
    from .service_projection_plan import UNITS
    unit=UNITS[mode]
    require(unit in ('producer','consumer_scale','borrowed_input')
            and len(epoch)==64 and all(r['epoch']==epoch and r['recovery_required'] is False
                                      for r in reports),'EP_PACKET_SESSION')
    if any('stream' in r for r in reports):
        return stream_join(reports,placement,group,k,
                lambda selected:packets(selected,placement,group,k=k,epoch=epoch,mode=mode,columns=columns),
                mode=mode,columns=columns)
    base=summarize(reports,placement,group,k=k,columns=columns)
    totals=[Counter() for _ in group]
    for records in zip(*(r['records'] for r in reports),strict=True):
        extent=records[0]['extent']
        inputs,column,digests=source_records(records,group,columns)
        origins,spans=roster(inputs,column,extent)
        if mode=='shared_int8':
            shared_read(records,sources=inputs)
        for member,rec,counts in zip(group,records,totals,strict=True):
            require(rec['frame_hash']==digests[member],'EP_PACKET_SOURCES')
            ids=torch.tensor(rec['ids'])
            first=placement.slots[placement.members.index(member)][0]
            alloc=ids.numel()
            if spans:
                rows=RoutedRows.from_dispatch(ids,ids,torch.tensor(rec['expanded']),
                        torch.tensor(rec['sizes']),spans,experts=len(placement.physical_to_logical),
                        local_start=first,allocation=alloc)
                batch=RoutedBatch.from_rows(rows,spans,len(origins))
                slots,owners,previous=rows.indices,rows.owners,batch.previous
            else:
                slots=owners=previous=()
            n=len(slots)
            require(rec['slots']==fingerprint(slots) and rec['owners']==fingerprint(owners)
                    and rec['previous']==fingerprint(previous) and rec['adjacent']==len(previous)
                    and len(rec['reads'])==2,'EP_PACKET_DESTINATION')
            counts.update(active=n,adjacent=len(previous))
            if mode=='shared_int8':
                local=Counter(origins[i][0] for i,_,_ in owners)
                require(all(local[d['engine']]==d['local'] for d in rec['reads'][0]['domains']),
                        'EP_SHARED_OWNER')
            changed=0
            for role,e in zip(('w13','w2'),rec['reads'],strict=True):
                delta=e['changed']
                require(e['role']==role and e['consumer_reads']==1 and e['source_intact'] is True
                        and e['valid']==n and e['skipped']==alloc-n and natural(delta) and delta<=n
                        and e['fused'] is (role=='w13'),'EP_PACKET_READER')
                if unit=='producer':
                    if role=='w13':
                        require(natural(e['codes']) and natural(e['scales'])
                                and max(e['codes'],e['scales'])<=delta<=e['codes']+e['scales'],
                                'EP_PACKET_ENCODING')
                    else:
                        require(e['reason']=='FUSED_SOURCE_UNEXPOSED' and delta==0,'EP_OPAQUE_SOURCE')
                if mode=='previous':
                    require(e['eligible']==len(previous) and delta<=len(previous)
                            and e['restored']==delta,'EP_PACKET_RESTORE')
                counts[role]+=delta
                changed+=delta
            counts['hits']+=int(changed>0)
    for result,c in zip(base,totals,strict=True):
        require(c['active']==result['active_pairs'],'EP_PACKET_TOTAL')
        n=result['steps']
        hits=c['hits']
        result.update(attempts=dict(attempts=n,hits=hits,consumed=hits,skips=n-hits,failed=0),
                      changed={role:c[role] for role in ('w13','w2')},adjacent=c['adjacent'],
                      dispatch_steps=len(result['active_steps']))
    return base

def shared_read(records,*,sources=None):
    """Count a hit only within one source scheduler with distinct members."""
    if sources is None:
        sources=records
    for report in records:
        require(len(report['reads'])==2,'EP_SHARED_READERS')
        reads=report['reads'][0]
        domains=reads['domains']
        active=[i for i,r in enumerate(sources) if not r['frame']['dummy']]
        require([d['engine'] for d in domains]==active,'EP_SHARED_ORIGIN')
        for d in domains:
            i=d['engine']
            f=sources[i]['frame']
            eligible=len(f['requests'])>=2
            val=d['scale_bits']
            # Legacy domain-only summaries have no per-request counts.
            tokens=valid_rows(f) if 'counts' in f or 'runner_extent' in f else f['total']
            require(d['members']==len(f['requests']) and d['tokens']==tokens and
                    ((eligible and natural(val) and 0<val<0x7f800000) or
                     (not eligible and val is None and d['changed']==0)),'EP_SHARED_BATCH')
            require(all(natural(d[x]) for x in ('local','codes','scales','changed')) and
                    max(d['codes'],d['scales'])<=d['changed']<=min(d['local'],d['codes']+d['scales']),
                    'EP_SHARED_COUNTS')
        require(all(sum(e[key] for e in domains)==reads[key] for key in ('codes','scales','changed')),
                'EP_SHARED_TOTAL')
    for ds in zip(*(r['reads'][0]['domains'] for r in records),strict=True):
        require(len({d['scale_bits'] for d in ds})==1,'EP_SHARED_SCALE')

# Only per-call resource limits are safety limits. The prefix is optional
# acceptance evidence and is never a source of scheduler step numbers.
SAMPLE_STEPS = 96
SAMPLE_ROWS = 4096


class Stream:
    """One ordered AllGather site. Fold only *completed* physical dispatches.

    The runtime already checked the signed inverse, both GMM arguments,
    return and crop. Keep the actual source domain and compact join keys
    even after detailed observations have stopped. Never count dummy rows.
    """
    def __init__(self, rank, column, placement, detail, *, generation, budget=None):
        self.rank, self.column = rank, tuple(column)
        self.engine = self.column.index(rank)
        self.slots = placement.slots[placement.members.index(rank)]
        self.detail = detail
        require(generation, 'EP_STREAM_GENERATION')
        self.state = dict(rank=rank, generation=generation, column=list(column), placement=placement.identity,
            completed=0, retained=0, physical_rows=0, tokens=0, local_tokens=0,
            max_batched_tokens=budget,peak_valid=0,peak_local_rows=0,peak_gathered=0,
            dispatch_steps=0, selector_reads=0, active_pairs=0, from_peer=0, remote_to_idle=0,
            excluded=0, hits=0, adjacent=0, last_business=0,
            slots=[0]*len(self.slots), per_engine=[0]*len(column),
            changed=dict(w13=0,w2=0), bad={}, reads=None,
            orders_sha256='', schedule='', selection='', transfer='', samples='')

    def complete(self, row, frames, plan, step):
        s=self.state
        extent=row['extent']
        require(natural(step) and step==s['completed']+1==row['step'] and
                natural(extent) and extent>0 and len(frames)==len(self.column)==2 and
                len(plan.logical)==2*extent and tuple(range(plan.local_start,plan.local_end))==self.slots,
                'EP_STREAM_STEP')
        sizes=[valid_rows(f) for f in frames]
        require(all(natural(n) and n<=extent for n in sizes) and
                max(f['total'] for f in frames)==extent and
                row['part']==row['parts'][self.engine], 'EP_STREAM_SOURCE')
        # DP columns may use different state slots. The same scheduling
        # domain, effective selections and actual gathered parts must agree.
        axis=[(f['dummy'],f['total'],f['counts'],f['requests']) for f in frames]
        require(not all(sizes) or set(axis[0][-1]).isdisjoint(axis[1][-1]),'EP_STREAM_DUPLICATE')
        if any('runner_extent' in f for f in frames):
            axis.append([f.get('runner_extent') for f in frames])
        logical=[plan.logical[i*extent:i*extent+n] for i,n in enumerate(sizes)]
        edge=row.get('edges',row)
        frame=frames[self.engine]
        if 'frame' in row:
            require(row['frame']==frame and row['returned']==frame['total']
                    and row['calls']==['w13','w2','combine','reduce_scatter'],'EP_STREAM_DISPATCH')
        for key in ('bad_scores','bad_prob','bad_input','bad_output'):
            bad=row[key]
            require(all(natural(i) and (sizes[self.engine]<=i<frames[self.engine]['total']
                    if key=='bad_output' else i<2*extent and i%extent>=sizes[i//extent])
                    for i in bad), 'EP_STREAM_BUSINESS_'+key)
            s['bad'][key]=s['bad'].get(key,0)+len(bad)
        if 'source' in edge:
            source=edge['source']
            keys=[] if frame['dummy'] else [key for key,n in zip(
                    frame['requests'],frame['counts'],strict=True) for _ in range(n)]
            # Persistent GatherStep proves local slots from its ballot and
            # the signed dispatch above. Transient route packets also name them.
            if 'decision' in edge:
                require(edge['decision']==s['generation'], 'EP_STREAM_BALLOT')
            else:
                require(edge['operation']==s['generation'] and tuple(edge['local'])==self.slots,
                        'EP_STREAM_OPERATION')
            require(edge['rank']==self.rank and edge['column']==list(self.column) and
                    edge.get('runner_extent')==frame.get('runner_extent') and
                    [v[0] for v in source if v is not None]==keys and
                    len(source)==frame['total'] and
                    all((v is not None)==(i<sizes[self.engine]) for i,v in enumerate(source)) and
                    all(v is None or v[-1]==edge['score_rows'][self.engine*extent+i]
                        for i,v in enumerate(source)) and
                    edge['final']==edge['local_reader'], 'EP_STREAM_RETURN')
        by=[0,0]
        for i,j in plan.local_order:
            source,offset=divmod(i,extent)
            if offset<sizes[source]:
                by[source]+=1
                slot=plan.mapping[plan.logical[i][j]]-plan.local_start
                require(0<=slot<len(self.slots),'EP_STREAM_SLOT')
                s['slots'][slot]+=1
        count=sum(by)
        require(edge.get('valid_local_pairs',count)==count,'EP_STREAM_PAIRS')
        if 'valid_by_engine' in edge:
            require(edge['valid_by_engine']==sizes, 'EP_STREAM_DOMAIN')
        changed=0
        scales=[]
        if 'reads' in row and 'slots' in row:
            require(len(row['reads'])==2,'EP_PACKET_READER')
            if 'domains' in row['reads'][0]:
                shared_read([row],sources=[dict(frame=f) for f in frames])
            for role,read in zip(('w13','w2'),row['reads'],strict=True):
                delta=read['changed']
                require(read['role']==role and read['valid']==count and read['consumer_reads']==1
                        and read['source_intact'] is True and natural(delta) and delta<=count,
                        'EP_STREAM_OPERAND')
                if 'restored' in read:
                    require(read['restored']==delta,'EP_PACKET_RESTORE')
                s['changed'][role]+=delta
                changed+=delta
                if 'domains' in read:
                    for d in read['domains']:
                        require(d['local']==by[d['engine']], 'EP_SHARED_OWNER')
                        scales.append([d['engine'],d['tokens'],d['members'],d['scale_bits']])
            s['adjacent']+=row['adjacent']
        elif 'overflow' in row or 'rounding' in row:
            changed=row.get('overflow',row.get('rounding'))['changed']
        # GatherRoute.finish has already checked the actual unpermute input,
        # crop and local reader. Do not count proposals or a failed dispatch.
        if 'selector_input' in row:
            require(row.get('unpermuted') and row.get('final') == row.get('local_reader')
                    and row.get('local_reader') and natural(changed)
                    and not ('overflow' in row and 'rounding' in row), 'EP_STREAM_READER')
            if 'overflow' in row:
                require(changed == len(row['omitted']) <= count and
                        bool(changed) == (row['before_weights'] != row['merge_weights']),
                        'EP_STREAM_OMISSIONS')
            s['route_changes'] = s.get('route_changes', 0) + changed
        elif not ('reads' in row and 'slots' in row):
            reads=row.get('physical_reads',row.get('reads'))
            if reads is not None:
                if not s['completed']:
                    s['reads']=reads
                require(s['reads']==reads and len(reads)==2,'EP_STREAM_READ_DRIFT')
        selector=None
        if 'selector_input' in edge:
            selector=[edge[key] for key in ('before_scores','selector_input','logical',
                                              'logical_sets','selected_weights')]
            if 'rounding' in edge:
                rr=edge['rounding']
                require(rr['valid_rows']==sum(sizes)>0 and natural(rr['changed']) and
                        rr['changed']==rr['changed_rows']<=sum(sizes) and
                        bool(rr['changed'])==(selector[0]!=selector[1]),'EP_STREAM_SELECTOR')
                # A replicated selector consumes scores even on an EP owner
                # which receives no dispatched pairs in this step.
                s['selector_reads']+=1
                selector.append(rr)
            else:
                require(selector[0]==selector[1],'EP_STREAM_SCORES')
        s['selection']=fingerprint([s['selection'],step,logical,scales,selector])
        s['transfer']=fingerprint([s['transfer'],step,row['parts']])
        s['schedule']=fingerprint([s['schedule'],step,axis,extent])
        s['orders_sha256']=fingerprint([s['orders_sha256'],step,plan.local_order])
        s['completed']=step
        s['physical_rows']+=len(self.column)*extent
        s['peak_gathered']=max(s['peak_gathered'],len(self.column)*extent)
        s['peak_valid']=max(s['peak_valid'],sizes[self.engine])
        s['peak_local_rows']=max(s['peak_local_rows'],frames[self.engine]['total'])
        s['tokens']+=sum(sizes)
        s['local_tokens']+=sizes[self.engine]
        if sizes[self.engine]:
            s['last_business']=step
        s['dispatch_steps']+=int(count>0)
        s['hits']+=int(changed>0)
        s['excluded']+=len(plan.local_order)-count
        s['active_pairs']+=count
        for i,n in enumerate(by):
            s['per_engine'][i]+=n
        s['from_peer']+=count-by[self.engine]
        if not sizes[self.engine]:
            s['remote_to_idle']+=count
        if self.detail and step<=SAMPLE_STEPS and s['physical_rows']<=SAMPLE_ROWS:
            s['samples']=fingerprint([s['samples'],row])
            s['retained']+=1
            return True
        return False

    def snapshot(self):
        from copy import deepcopy
        return deepcopy(self.state)


def sample_count(report):
    count=len(report['records'])
    stream=report.get('stream')
    if stream is None:
        return report['completed_steps']
    all_streams=stream if isinstance(stream,list) else [stream]
    require(all_streams and all(s['completed']==report['completed_steps'] and
            s['retained']==count<=min(SAMPLE_STEPS,s['completed']) for s in all_streams),
            'EP_STREAM_LENGTH')
    return count


def validate_streams(rows,placement,members,k,steps):
    """Join every completed step by ordered reader, column and selector."""
    require(len(rows)==len(members)==len(set(members)) and set(members)==set(placement.members)
            and natural(steps) and natural(k) and k>0, 'EP_STREAM_ROSTER')
    require(all(row.get('stream') and row['pending_join'] is True and
                not row['first_failure'] and not row['open_step']
                and not row.get('recovery_required') for row in rows),'EP_STREAM_INCOMPLETE')
    states=[row['stream'] for row in rows]
    peers=dict(zip(members,states,strict=True))
    require(len({(s['schedule'],s['selection'],s['retained'],s['tokens'],s['physical_rows'],s['selector_reads'],
                  s['peak_gathered'],s['max_batched_tokens'])
                 for s in states})==1,'EP_STREAM_DRIFT')
    for rank,report,s in zip(members,rows,states,strict=True):
        col=s['column']
        slots=placement.slots[placement.members.index(rank)]
        require(s['generation']==(report.get('epoch') or report.get('decision') or report.get('ticket'))
                and s['rank']==rank and s['placement']==placement.identity and
                report['steps']==report['completed_steps']==s['completed']==steps and
                len(col)==len(set(col))==2 and rank in col and all(p in peers and
                peers[p]['column']==col and peers[p]['transfer']==s['transfer'] for p in col)
                and sum(peers[p]['local_tokens'] for p in col)==s['tokens'],'EP_STREAM_COLUMN')
        count=sample_count(report)
        budget=s['max_batched_tokens']
        require(all(natural(s[k]) for k in ('peak_valid','peak_local_rows','peak_gathered')) and
                s['peak_valid']<=s['peak_local_rows']<=s['peak_gathered']//len(col) and
                s['peak_gathered']<=s['physical_rows'] and
                (budget is None or natural(budget) and s['peak_valid']<=budget),'EP_STREAM_EXTENTS')
        require(count==s['retained'] and len(s['slots'])==len(slots) and
                len(s['per_engine'])==len(col) and
                all(natural(z) for z in [*s['slots'],*s['per_engine'],s['hits'],s['dispatch_steps'],s['selector_reads'],
                    s['tokens'],s['local_tokens'],s['remote_to_idle'],s['last_business'],s['excluded']])
                and natural(s['active_pairs']) and natural(s['from_peer'])
                and sum(s['slots'])==s['active_pairs']==sum(s['per_engine'])
                and (s['local_tokens'] or s['remote_to_idle']==s['from_peer']==s['active_pairs'])
                and s['remote_to_idle']<=s['from_peer']==s['active_pairs']-s['per_engine'][col.index(rank)]
                and max(s['hits'],s['dispatch_steps'],s['last_business'],s['selector_reads'])<=steps,
                'EP_STREAM_COUNTS')
        digest=''
        for i,row in enumerate(report['records'],1):
            require(row['step']==i,'EP_STREAM_SAMPLE_STEP')
            digest=fingerprint([digest,row])
        require(digest==s['samples'],'EP_STREAM_SAMPLE')
    require(sum(s['active_pairs'] for s in states)==states[0]['tokens']*k and
            all(sum(s['per_engine'][e] for s in states)==peers[r]['local_tokens']*k
                for e,r in enumerate(states[0]['column'])), 'EP_STREAM_PAIRS')
    return states


def stream_join(reports,placement,group,k,join,*,mode=None,columns=None,owners=None):
    """Replay the bounded prefix only. Streaming totals refer to the whole run."""
    streams=validate_streams(reports,placement,group,k,reports[0]['steps'])
    if owners is not None:
        expected={r:[t[i] for t in owners.tp] for team in owners.tp for i,r in enumerate(team)}
    elif columns is not None:
        expected={r:list(columns.column[r]) for r in group}
    else:
        expected={r:list(group) for r in group}
    require(all(s['column']==expected[r] for s,r in zip(streams,group,strict=True)),
            'EP_STREAM_MEMBERS')
    selected=[]
    for row in reports:
        n=sample_count(row)
        clipped=dict(row,steps=n,completed_steps=n)
        del clipped['stream']
        selected.append(clipped)
    results=join(selected)
    for row,report,s,rank in zip(results,reports,streams,group,strict=True):
        n=s['completed']
        seen=placement.slots[placement.members.index(rank)]
        dispatch=s['dispatch_steps']
        hits=s['hits'] if mode else dispatch
        selector=s['selector_reads']
        require(hits<=selector if mode=='router_round' else selector==0 and hits<=dispatch,
                'EP_STREAM_CONSUMPTION')
        require(row['active_pairs']<=s['active_pairs'] and row['attempts']['hits']<=hits,
                'EP_STREAM_SAMPLE_COUNTS')
        if owners is not None and mode in ('router_round','expert_overflow'):
            field = 'rounding' if mode == 'router_round' else 'overflow'
            retained = sum(r.get(field, {}).get('changed', 0) for r in report['records'])
            if 'route_changes' in s:
                total = s['route_changes']
                maximum = s['tokens'] if mode == 'router_round' else s['active_pairs']
                remaining = hits - row['attempts']['hits']
                require(natural(total) and retained <= total <= maximum
                        and remaining <= total - retained and bool(remaining) == (total > retained)
                        and remaining <= n - s['retained'], 'EP_STREAM_ROUTE_CHANGES')
            elif n != s['retained']:
                require(False, 'EP_STREAM_ROUTE_EVIDENCE')
        if n==s['retained']:
            require((row['active_pairs'],row['from_peer'],row['remote_to_idle'],row['attempts']['hits'])
                    ==(s['active_pairs'],s['from_peer'],s['remote_to_idle'],hits),
                    'EP_STREAM_LIVE_COUNTS')
        row.update(steps=n,completed_steps=n,stream=s,retained_steps=s['retained'],
                   sample_complete=n==s['retained'],active_pairs=s['active_pairs'],
                   from_peer=s['from_peer'],remote_to_idle=s['remote_to_idle'],
                   readers=2*dispatch+selector,selector_reads=selector,
                   attempts=dict(attempts=n,hits=hits,consumed=hits,skips=n-hits,failed=0),
                   dispatch_steps=dispatch,nonbusiness_exceptions=s['bad'],orders_sha256=s['orders_sha256'],
                   per_engine={str(i):c for i,c in enumerate(s['per_engine']) if c},
                   experts_seen=sorted(x for x,v in zip(seen,s['slots'],strict=True) if v))
        if mode and owners is None:
            row.update(changed=s['changed'],adjacent=s['adjacent'])
    return results
