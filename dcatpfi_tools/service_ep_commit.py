"""Join the four physical W4 owners inside an exclusive PairedControl operation.

No scheduler or write permission lives here. The operation that supplied the
ordered groups also owns the ingress hold. A terminal receipt never releases it.
"""
from copy import deepcopy

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_expert_ownership import require
from .service_replica_target import ExpertWriteGroup


class ColumnCommit:
    """One immutable selection, a single preparation round and no retry after a partial write."""

    def __init__(self, group, ctx, *, groups, boots):
        require(type(group) is ExpertWriteGroup and group.restart_key is None and ctx.prefix,
                'EP_COMMIT_POLICY')
        self.group=group.with_restart(ctx)
        self.group.column_placement()
        self.members=tuple((r,boot) for r,boot,*_ in group.bindings)
        self.groups=group.routing[0]
        require(fingerprint(groups)==fingerprint(self.groups)
                and boots=={str(r):boot for r,boot in self.members},'EP_COMMIT_IDENTITY')
        self.phase='selected'
        self.digest=self.group.digest
        self.ready=self.applied=self.attachments=None

    def _enter(self, phase):
        require(self.phase!='restart_pending','EP_COMMIT_TERMINAL')
        prior=self.phase
        self.phase='uncertain'
        require(prior==phase and self.group.digest==self.digest,'EP_COMMIT_STATE')

    def prepare(self, rows):
        self._enter('selected')
        proof=self.group.reconcile(rows,phase='ready')
        self.ready=proof['ballot']
        self.phase='ready'
        return proof

    def wrote(self, rows):
        self._enter('ready')
        proof=self.group.reconcile(rows,phase='applied')
        require(proof['ballot']==self.ready,'EP_COMMIT_BALLOT')
        self.applied=deepcopy(rows)
        self.readbacks=fingerprint(rows)
        self.phase='applied'
        return proof

    def attached(self, rows):
        self._enter('applied')
        require(type(rows) in (list,tuple) and len(rows)==len(self.members)
                and fingerprint(self.applied)==self.readbacks,'EP_COMMIT_ATTACH')
        for row,observed in zip(rows,self.applied,strict=True):
            require(fingerprint(row)==fingerprint(attached_record(observed,self.readbacks)),
                    'EP_COMMIT_ATTACH')
        self.attachments=fingerprint(rows)
        self.phase='attached'
        return dict(group=self.digest,decision=self.ready,attachments=self.attachments,
                    actual_consumption=None,qualification_granted=False)

    def consumed(self, reports):
        self._enter('attached')
        require(fingerprint(self.applied)==self.readbacks,'EP_COMMIT_READBACK')
        proof=self.group.reconcile_columns(self.applied,reports)
        self.phase='attached'
        return proof

    def stopped(self, ctx, operation, receipts):
        self._enter('attached')
        require(fingerprint(self.applied)==self.readbacks,'EP_COMMIT_READBACK')
        proof=self.group.stopped(self.applied,receipts,ctx=ctx,operation=operation)
        self.phase='restart_pending'
        return dict(proof,attachments=self.attachments,readbacks=self.readbacks,
                    outcome='restart_required',release_allowed=False)


def attached_record(local, readbacks):
    return dict(rank=local['rank'],boot=local['boot'],group=local['group'],
                ballot=local['ballot'],readback=fingerprint(local),readbacks=readbacks,
                installed=True,actual_consumption=None)


def column_summary(group,placement,applied,ballot,workers,layers,samples,steps):
    """Join cumulative physical reads without inferring dispatches from capacity."""
    from fault_injection.b3.service_expert_domain import proposal_spec
    from fault_injection.b3.service_expert_exchange import _digest, _read
    from fault_injection.b3.service_expert_join import validate_streams
    from fault_injection.b3.service_expert_ownership import slot_coverage
    from fault_injection.b3.service_projection_plan import UNITS

    tp,ep,experts,k,_=group.routing
    members=tuple(b[0] for b in group.bindings)
    columns={rank:[g[i] for g in tp] for team in tp for i,rank in enumerate(team)}
    local=experts//len(ep)
    unit=UNITS[proposal_spec(group.name,group.encoding)[0].mode]
    axis=None
    summary=[[] for _ in members]
    stamp=[]
    for j,layer in enumerate(layers):
        rows=[w[j] for w in workers]
        streams=validate_streams(rows,placement,members,k,steps)
        # Axis and member order must match across layers. Selections need not.
        current=[(s['schedule'],s['tokens'],s['local_tokens'],s['physical_rows'],
                  s['max_batched_tokens'],s['peak_valid'],s['peak_local_rows'],s['peak_gathered'])
                 for s in streams]
        require(axis is None or current==axis,'EP_COLUMN_SCHEDULE')
        axis=current
        stamp.append(fingerprint(streams))
        events=samples[j::len(layers)]
        complete=len(events)==steps
        def covers(total,seen):
            return total==seen if complete else total>=seen
        require(covers(streams[0]['tokens'],sum(a['tokens'] for a in events)),'EP_COLUMN_TOKENS')
        for i,(rank,s) in enumerate(zip(members,streams,strict=True)):
            require(s['column']==columns[rank] and _digest(s['orders_sha256'])
                    and _digest(s['schedule']) and type(s['reads']) in (list,tuple)
                    and all(r['reads']==s['reads'] for r in rows[i]['records']),
                    'EP_COLUMN_STREAM')
            layout=group.writers[i][j]
            write=applied[i]['layers'][j]
            coverage=slot_coverage(layout,write,local)
            flags=_read(dict(reads=s['reads'],encoding=group.encoding),group.bindings[i],
                        layout,coverage,'AllGather',unit,layer,j,rank,ballot,local,
                        fingerprint(write['slot_deltas']))
            # A changed storage cell only counts when a real token reached
            # that slot. Unknown packing order stays unresolved, not changed.
            operands={}
            for role,states in flags.items():
                operands[role]={key:sum(n for n,flag in zip(s['slots'],states,strict=True)
                                        if flag is expected)
                                for key,expected in (('changed',True),('unchanged',False),
                                                     ('unresolved',None))}
            totals=dict(actual_pairs=s['active_pairs'],remote=s['from_peer'],
                        remote_idle=s['remote_to_idle'],excluded=s['excluded'])
            seen=[o for event in events for o in event['owners'] if o['rank']==rank]
            calls=s['dispatch_steps']
            require(len(seen)==len(events) and bool(calls)==bool(totals['actual_pairs'])
                    and calls<=totals['actual_pairs']
                    and covers(calls,sum(o['actual_pairs']>0 for o in seen))
                    and all(covers(n,sum(o[key] for o in seen)) for key,n in totals.items())
                    and all(covers(n,sum(o['operands'][role][key] for o in seen))
                            for role,counts in operands.items() for key,n in counts.items()),
                    'EP_COLUMN_STREAM_COUNTS')
            summary[i].append(dict(rank=rank,layer=layer,tokens=s['tokens'],dispatch_steps=calls,
                ordered_pairs=s['orders_sha256'],operands=operands,**totals))
    return summary,fingerprint([samples,stamp])
