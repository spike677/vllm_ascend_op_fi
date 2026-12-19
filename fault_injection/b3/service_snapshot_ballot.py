"""Receipt checks for the pre-copy and post-copy barriers, inside one drain.

One local container supplies a common monotonic clock and device namespace.
Successful checks are observations, not reservations against external clients.
"""
from .environment import fingerprint
from .service_snapshot_budget import OBJECT, fleet, workspace
from .service_projection import require


def grant_inputs(operation, rank, boot, scope, mode, cap, fields):
    return dict(operation=operation, rank=rank, boot=boot, scope=scope,
                mode=mode, capacity=cap, fields=fields)


def _linear_fields(mode, paths, readback, fields):
    """Check the whole named operand set before anyone allocates a copy.

    The linear adapters pin unpadded INT8 weights and one BF16 scale per
    output channel. An FP32 copy is optional only if it was not observed.
    Weight offsets, when present, are readback-only. The grouped W13
    representation has its own byte accounting in check_sizes().
    """
    require(mode in ('weight','weight_scale') and all(
            type(n) is int and n>0 for n in readback.values()), 'QMM_BARRIER_BYTES')
    mutable = set()
    allowed = set()
    for path in paths:
        weight = path+'.weight'
        scale = path+'.weight_scale'
        derived = scale+'_fp32'
        allowed.update((weight,scale,derived,path+'.weight_offset'))
        width,tail = divmod(readback[scale],2)
        require(not tail and width and readback[weight]%width==0, 'QMM_BARRIER_CHANNELS')
        mutable.add(weight if mode=='weight' else scale)
        if derived in readback:
            require(readback[derived]==4*width, 'QMM_BARRIER_DERIVED_BYTES')
            if mode=='weight_scale':
                mutable.add(derived)
    require(readback.keys()<=allowed and fields.keys()==mutable, 'QMM_BARRIER_DERIVED_SET')
    # The reviewed shards have equal widths. Their bytes need not be
    # equal. Content is compared separately in the actual replica domains.
    return fingerprint(dict(fields=fields,readback=readback))


def verify_measurement(rows, members, sites, mode, phase, interval, op, *, prepared=None):
    from .service_projection_snapshots import BUDGET, snapshot_fields

    pre=phase=='budget'
    require(phase in ('budget','reserved') and pre==(prepared is None)
            and (pre or len(prepared)==len(members)) and len(members)>1
            and len(set(members))==len(members)
            and [r['rank'] for r in rows]==list(members)==[s['rank'] for s in sites],
            'QMM_BARRIER_ROSTER')
    start,stop=interval
    require(type(start) is type(stop) is int and 0<start<=stop,'QMM_BARRIER_CLOCK')
    receipts=[]
    votes={}
    layout=None
    generation=None
    for i,(rank,site,row) in enumerate(zip(members,sites,rows,strict=True)):
        record=row['demand']
        cap=record['capacity']
        inv=cap['inventory']
        fields=record['fields']
        current=(row['service'],row['owner'],row['generation'],row['name'],row['site'])
        generation=generation or current
        require(current==generation and row['action']=='enable' and row['stage']==phase
                and row['ok'] is row['synchronized'] is True and row['binding'] is None
                and record['operation']==row['operation']==op and op
                and record['rank']==cap['rank']==rank and record['boot']==cap['boot']==row['boot']
                and record['scope']==site['ticket'] and record['mode']==inv['mode']==mode
                and type(cap['at_ns']) is int and start<=cap['at_ns']<=stop,
                'QMM_BARRIER_IDENTITY')
        paths,_,required,optional=snapshot_fields(site['dispatch'],mode)
        grouped=site['dispatch'].get('reader_kind')=='w13_channel_pair'
        require(paths and required<=set(fields)<=required|optional and not inv['aliases']
                and inv['within_scope'] is True and inv['logical']==inv['allocations']==len(fields)
                and cap['host']=='local-instance' and cap['device'].startswith('npu:')
                and cap['device'][4:].isdecimal() and cap['device']=='npu:'+str(int(cap['device'][4:])),
                'QMM_BARRIER_LAYOUT')
        sizes=[]
        for label,field in fields.items():
            expected=('fp32_in_int64' if grouped else 'int8' if mode=='weight' else 'float32' if label in optional else 'bfloat16')
            require(field['encoding']==expected and type(field['bytes']) is int and field['bytes']>0,
                    'QMM_BARRIER_FIELD')
            sizes.append(field['bytes'])
        readback=inv['readback_bytes']
        fixed={p+'.'+suffix for p in paths for suffix in ('weight','weight_scale')}
        if grouped:
            from .service_expert_w13 import check_sizes
            fixed=check_sizes(site['dispatch'],readback,len(members))
        require(fixed<=readback.keys()
                and all(readback.get(k)==v['bytes'] for k,v in fields.items()),'QMM_BARRIER_READBACK')
        if not grouped:
            actual=_linear_fields(mode,paths,readback,fields)
            require(layout is None or layout==actual, 'QMM_BARRIER_LINEAR_LAYOUT')
            layout=actual
        require(sum(sizes)==inv['resident_bytes']<=inv['rank_limit']==BUDGET[mode]
                and max(sizes)==inv['largest_bytes']<=inv['object_limit']==OBJECT[mode]
                and cap['temporary']==workspace(inv),'QMM_BARRIER_COST')
        if pre:
            require(row['allocated']==0,'QMM_BARRIER_EARLY_COPY')
        else:
            prev=prepared[i]
            undo=prev['undo']
            before=undo['capacity']
            require(prev['unmodified']['bytes']==sum(readback.values())
                    and prev['unmodified']['count']==len(readback),'QMM_BARRIER_READBACK_TOTAL')
            require(prev['operation']==op and prev['stage']=='drained' and prev['ok'] is True
                    and prev['rank']==rank and prev['boot']==cap['boot'] and site['ticket']==undo['scope']
                    and row['allocated']==undo['bytes']==inv['resident_bytes']
                    and all(before[k]==cap[k] for k in ('inventory','host','device','rank','boot','temporary'))
                    and before['at_ns']<=undo['copy_start']<=undo['copy_end']<=start
                    and {k:v['nbytes'] for k,v in undo['before'].items()}=={k:v['bytes'] for k,v in fields.items()},
                    'QMM_BARRIER_ALLOCATION')
        receipts.append(dict(cap,operation=op))
        votes[str(rank)]=fingerprint(record)
    require(len({c['device'] for c in receipts})==len(members),'QMM_BUDGET_SHARED_DEVICE')
    result=fleet(members,receipts,resident_held=not pre)
    require(result['capacity_checked'],'QMM_SET_CAPACITY '+str(result['gaps'])[:100])
    return dict(votes=votes,usage=result,interval=list(interval))


def verify_barriers(mode,sites,members,evidence,*,placement=None):
    before=evidence['allocation_budget']
    after=evidence['remaining_budget']
    holding=evidence['drained']
    op=evidence['operation']
    require(verify_measurement(evidence['budget'],members,sites,mode,'budget',before['interval'],op)==before
            and verify_measurement(evidence['reserved'],members,sites,mode,'reserved',after['interval'],
                                   op,prepared=holding)==after,'QMM_BARRIER_RECORD')
    if sites[0]['dispatch'].get('reader_kind')=='w13_channel_pair':
        from .service_expert_w13 import check_agreement
        check_agreement(op,holding,evidence['reserved'],members,placement=placement)
    for rank,proposal,ready,reserved in zip(members,evidence['budget'],holding,evidence['reserved'],strict=True):
        snap=ready['undo']
        require(proposal['demand']['capacity']==snap['capacity']
                and before['votes'][str(rank)]==snap['approved']
                and before['interval'][1]<=snap['copy_start'] and proposal['demand']['fields']==reserved['demand']['fields']
                and all(proposal[k]==ready[k]==reserved[k] for k in ('service','owner','generation','name','site')),
                'QMM_BARRIER_PROVENANCE')
