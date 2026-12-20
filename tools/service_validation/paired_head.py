"""Validate ordered vocabulary shards per engine. No TP1 extrapolation."""
from collections import Counter

from fault_injection.b3.service_catalogue import CONTRACTS,VOCAB_NAME,ORDER_NAME,NONFINITE_NAME,RANGE_NAME
from .dedicated_review import require
from .paired_text import digest,natural


FIELDS={VOCAB_NAME:'vocabulary',ORDER_NAME:'reduction',NONFINITE_NAME:'nonfinite',RANGE_NAME:'cancellation'}
DELTAS={'baseline_deltas','order_deltas','output_deltas','tree_deltas'}
BOUNDARY={'nonfinite','positive_inf','negative_inf','nan','zeros','finite_nonzero'}


def _selection(s,capacity,name):
    keys,slots=s['requests'],s['slots']
    n=len(keys)
    done,lens,take=s['done'],s['lengths'],s['scheduled']
    require(0<n==len(set(keys))==len(slots)==len(set(slots))<=capacity
            and all(digest(k) for k in keys) and all(natural(k) and k<capacity for k in slots)
            and all(len(v)==n and all(natural(i) for i in v) for v in (done,lens,take,s['positions']))
            and all(0<=a<=b and c>0 for a,b,c in zip(done,lens,take)),'HEAD_SCHEDULE')
    valid=[i for i in range(n) if done[i]+take[i]>=lens[i]]
    selected=[] if name==RANGE_NAME and len(valid)<n else valid
    require(s['valid']==valid and s['selected']==selected,'HEAD_VALID_ROWS')
    return len(selected)


def assess(name,facts,n,columns,owner):
    """Keep order sensitivity, baseline segmentation and delivered effects independent."""
    if name==VOCAB_NAME or n==0:
        require(facts is None,'HEAD_UNEXPECTED_EDIT')
        return int(owner and n>0)
    size=n*columns
    require(isinstance(facts,dict) and all(natural(i) for i in facts.values()),'HEAD_READ_FACTS')
    if name==ORDER_NAME:
        require(facts.keys()==DELTAS and all(x<=size for x in facts.values()),'HEAD_REDUCTION')
        return int(facts['output_deltas']>0)
    if name==NONFINITE_NAME:
        require(facts==dict(changed=n),'HEAD_NONFINITE')
        return 1
    require(name==RANGE_NAME and facts.keys()==BOUNDARY and
            facts['nonfinite']==facts['nan']+facts['positive_inf']+facts['negative_inf'] and
            facts['nonfinite']+facts['zeros']+facts['finite_nonzero']==size,'HEAD_RANGE')
    return 1


def _ownership(name,site,rank,index,rep,totals,selected,nsteps,rows):
    block=rep[FIELDS[name]]
    p=site['ownership']['partition']
    spec=CONTRACTS[name]
    owner=name==VOCAB_NAME and rank==site['dispatch']['owner']
    require(block['partition']==p and block['member']==index and block['joined']==nsteps
            and rep['persistent_writes']==int(owner) and len(rep['persistent_sha256'])==int(owner),
            'HEAD_COLUMN')
    if name==VOCAB_NAME:
        patch=block['patch']
        require(block['rank']==rank and block['owner']==site['dispatch']['owner']
                and block['output_rows']==rows,'HEAD_VOCAB')
        if not owner:
            require(patch is None and not site['ownership']['local_rows'],'HEAD_NONOWNER_WRITE')
        else:
            require(patch['gain']==spec.gain and patch['source']==site['operands']['weight']['sha256']
                    and digest(patch['result']) and rep['persistent_sha256']==[patch['result']]
                    and patch['result']!=patch['source'] and patch['changed_codes']>0
                    and patch['changed_elements']>0 and patch['equal_rows']==[[0,1],[0,2],[1,2]],
                    'HEAD_COLLISION')
    elif name==ORDER_NAME:
        require(block['reverse_received_rows']==rows and block['groups']==spec.gain and
                block['partial_dtype']==block['accumulator_dtype']=='torch.bfloat16' and
                all(block[k]==totals[k] for k in DELTAS),'HEAD_REVERSE_READ')
    elif name==NONFINITE_NAME:
        require(block['received_rows']==block['changed']==rows and block['stage']=='projection_output'
                and block['global_column']==p['shard']['org_vocab_start_index'],'HEAD_SENTINEL_COLUMN')
    else:
        require(block['received_rows']==rows and block['operand_reads']==selected
                and not block['accumulator_proven'] and not block['output_replaced']
                and all(block.get(k,0)==totals[k] for k in BOUNDARY),'HEAD_REAL_OPERANDS')


def summarize(owners,ids,name,reports,previous,sites):
    owners.verify_identities(ids)
    require(name in FIELDS and set(reports)==set(owners.members) and
            (previous is None or set(previous)==set(reports)) and
            len(owners.tp)==2 and all(len(t)==2 for t in owners.tp),'HEAD_ALL_WORKERS')
    spec=CONTRACTS[name]
    groups=[]
    claimed=set()
    for engine,team in enumerate(owners.tp):
        copies=None
        changes=[]
        readers=[]
        details=[]
        same_call=False
        for index,rank in enumerate(team):
            site=sites[str(rank)]
            x=reports[rank]
            axis=x['replica_axis']
            steps=axis['steps']
            require(site['dispatch']['group']==list(team) and site['rank']==rank
                    and x['mode']==spec.mode and x['gain']==spec.gain and x['role']==spec.role.key
                    and x['reader']==spec.role.reader('q4') and x['first_failure'] is None
                    and x['pins']>0 and not x['idle'] and x['rejected']==x['missing']==0
                    and axis['engine']==engine and axis['omitted']==axis['outside']==0
                    and axis['sampled']==x['steps']==len(steps),'HEAD_DELIVERY')
            start=0
            if previous:
                old=previous[rank]['replica_axis']['steps']
                start=len(old)
                require(steps[:start]==old,'HEAD_HISTORY')
            past=set()
            counts=Counter()
            totals=Counter()
            delta=Counter()
            n=pad=changed=selected=hits=read=0
            coordinates=[]
            owner=name==VOCAB_NAME and site['dispatch']['owner']==rank
            for i,s in enumerate(steps):
                k=_selection(s,ids[0]['runtime']['capacity'],name)
                coordinates.append({field:value for field,value in s.items() if field!='facts'})
                hit=assess(name,s['facts'],k,site['ownership']['partition']['weight_rows'],owner)
                n+=k
                pad+=len(s['requests'])-k
                hits+=hit
                selected+=int(k>0)
                totals.update(s['facts'] or {})
                if i<start:
                    past.update(s['requests'])
                else:
                    require(past.isdisjoint(s['requests']),'HEAD_REQUEST_REUSED')
                    counts.update(dict(zip(s['requests'],s['scheduled'])))
                    changed+=hit
                    read+=k
                    delta.update(s['facts'] or {})
                    if name==ORDER_NAME and hit and s['facts']['order_deltas']:
                        same_call=True
            _ownership(name,site,rank,index,x,totals,selected,len(steps),n)
            if name==RANGE_NAME:
                require(x['cancellation']['partial_skips']==len(steps)-selected,'HEAD_PARTIAL')
            require(x['attempts']==dict(attempts=len(steps),consumed=len(steps),failed=0,
                    hits=hits,skips=len(steps)-hits) and x['readers']==n and x['padding']==pad,'HEAD_COUNTS')
            current=(coordinates,start,x['membership_sha256'])
            require(copies is None or copies==current,'HEAD_TP_ORDER')
            copies=current
            changes.append(changed)
            readers.append(read)
            details.append(dict(delta))
        require(claimed.isdisjoint(past|set(counts)),'HEAD_DP_REQUEST')
        claimed.update(past|set(counts))
        groups.append(dict(engine=engine,members=list(team),unique=len(counts),scheduled=sorted(counts.values()),
            batches=[len(s['requests']) for s in steps[start:]],changed_by_shard=changes,
            reads_by_shard=readers,changed_and_read=any(changes) and all(readers),boundary_reads=0,
            deltas=details,order_and_output_same_call=same_call,order_sensitive=(any(d.get('order_deltas',0)>0 for d in details)
                                           if name==ORDER_NAME else None)))
    return groups

def check_recovery(previous,evidence,sites,key):
    """Only the bound row-12 owner should have a small physical undo record."""
    result={}
    for prepared,applied in zip(evidence['prepared_workers'],evidence['applied'],strict=True):
        rank=applied['rank']
        site=sites[str(rank)]
        require(prepared['rank']==rank and rank in previous and rank not in result
                and prepared['binding']==key and applied['operands']==site['replica']
                and applied['idle_audit'] and applied['restored'] and applied['bytes_verified']
                and all(applied[k]==0 for k in ('leases','owners','bindings','hooks')),'HEAD_RESTORE_OWNER')
        report=previous[rank]
        require(report==prepared['report'],'HEAD_LAST_QUERY')
        final=dict(applied['final'])
        proof=[]
        if key[3]==VOCAB_NAME:
            proof=final.pop('physical_recovery')
            w=site['operands']['weight']
            wanted=([dict(before_sha256=w['sha256'],restored_sha256=w['sha256'],
                          bytes=2*w['shape'][1]*len(w['local_rows']))] if w['local_rows'] else [])
            require(proof==wanted,'HEAD_UNDO_BYTES')
        require(report==final,'HEAD_RESTORE_REPORT')
        result[str(rank)]=proof
    require(set(result)==set(map(str,previous))==set(sites),'HEAD_RESTORE_MEMBERS')
    return result


def verdict(name,waves,sites):
    """Never infer order sensitivity from a changed output or from another engine."""
    engines={}
    for wave in waves:
        for g in wave['groups']:
            e=engines.setdefault(g['engine'],dict(members=g['members'],valid_rows=0,
                delivered=0,order_sensitive=0,order_and_output=0))
            require(g['members']==e['members'],'HEAD_GROUP_DRIFT')
            e['valid_rows']+=g['reads_by_shard'][0]
            e['delivered']+=int(g['changed_and_read'])
            if name==ORDER_NAME:
                e['order_sensitive']+=int(g['order_sensitive'])
                e['order_and_output']+=int(g['order_and_output_same_call'])
    require(len(engines)==2 and {r for e in engines.values() for r in e['members']}==
            {int(r) for r in sites},'HEAD_ENGINE_SET')
    return dict(vocabulary_groups=engines,
                both_groups_consumed=all(e['valid_rows'] and e['delivered'] for e in engines.values()),
                order_demonstrated=(all(e['order_and_output'] for e in engines.values())
                                    if name==ORDER_NAME else None),
                kernel_overflow_proven=False)