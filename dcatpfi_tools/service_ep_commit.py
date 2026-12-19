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
