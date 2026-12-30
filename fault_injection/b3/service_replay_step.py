"""Stage a private copy of one eligible row per sequence for its real first reader."""
from collections import Counter
from hashlib import sha256

import torch

from .quant_squeeze_v2 import require, _hash
from .service_replay_ops import row_in_span, replay_row, evidence
from .service_prepared_text import TextOperand


def _digest(data):
    return sha256(repr(data).encode('ascii')).hexdigest()


class ReplayStep(TextOperand):
    def __init__(self,live):
        super().__init__(live)
        self.model=live.model
        self.routes=Counter()
        self.produced=Counter()
        self.tiling=None
        self.reset()

    def reset(self):
        self.refused=bool(self.live.first_failure)
        self.scope=None
        self.seen=False

    def reject(self,exc):
        if not self.refused:
            self.refused=True
            message=str(exc)
            code=message[:152] if message.startswith(('MASS_','QSA_','TEXT_','D032_')) else type(exc).__name__
            self.live.first_failure=self.live.first_failure or code
            self.live.stats.record('FAILED',error=code)
        self.live.pending=None
        self.scope=None

    def begin(self,query,positions,table,*,window=None):
        require(not self.seen and self.scope is None and self.live.pending is None
                and self.live.bound(),'MASS_STEP')
        self.seen=True
        n=len(positions)
        info=self.frame(n)
        require(n==info[1] and query.shape==(n,self.live.heads,self.live.dim)
                and query.dtype==torch.bfloat16 and len(table)==len(info[0]),'MASS_LIVE_QUERY')
        targets={}
        if self.live.spec.mode!='query_shape_tiling':
            for i,span in enumerate(info[0]):
                row=row_in_span(span,positions,group_size=self.live.spec.gain,window=window)
                if row is not None:
                    targets[row]=(i,positions[row])
        self.scope=dict(query=query,table=table,targets=targets,info=info,parts={},outputs={})

    def stage(self,row,producer,ordered,pages,k,v,out,scale,*,sink=None):
        s=self.scope
        require(row in s['targets'] and row not in s['parts'] and len(k)==len(ordered)
                and len(set(ordered))==len(ordered),'MASS_DUPLICATE')
        seq,pos=s['targets'][row]
        require(all(0<=p<=pos for p in ordered),'MASS_NOT_CAUSAL')
        group=self.live.spec.gain
        base=dict(row=row,request=seq,position=pos,producer=producer,keys=len(k),
                  group=group,order_sha256=_digest(ordered),pages_sha256=_digest(pages),
                  first_keys=ordered[:group],sink_once=sink is not None)
        s['parts'][row]=base
        if len(k)<=group:
            base['skip']='ONE_GROUP'
            return
        q=s['query'][row]
        pair=replay_row(q,k,v,out,scale=scale,group_size=group,sink=sink)
        delta=evidence(pair,out)
        # A numerically indistinguishable replay is a skip. Never claim the
        # error of the independent FP32 recomputation as a replay effect.
        base.update(delta)
        peak = max(out.float().abs().amax().item(), pair.normal.float().abs().amax().item())
        require(delta['normal_to_native']['maximum'] <= .05 * (1 + peak), 'MASS_REFERENCE_GAP')
        if not delta['replay_to_normal']['count'] or not delta['replay_to_native']['count']:
            base['skip']='NO_REPLAY_DELTA'
            return
        if delta['replay_to_normal']['l1'] <= delta['normal_to_native']['l1']:
            base['skip']='BELOW_NATIVE_NOISE'
            return
        s['outputs'][row]=(out.clone(),pair.fault)
        if s['info'][-1]:
            base.update(native=_hash(out),normal=_hash(pair.normal),fault=_hash(pair.fault),
                        query=_hash(q),key=_hash(k),value=_hash(v),scale=scale,
                        normalizer=_hash(pair.denominator),replayed=_hash(pair.replayed),
                        numerator=_hash(pair.numerator),fault_normalizer=_hash(pair.fault_denominator),
                        sink_mass=_hash(pair.sink),maximum=_hash(pair.maximum))

    def commit(self,out):
        """Verify native publication and all targets before exposing a private operand."""
        s,self.scope=self.scope,None
        require(s is not None and s['parts'].keys()==s['targets'].keys()
                and out.shape==s['query'].shape and out.dtype==torch.bfloat16,
                'MASS_UNSEEN_TARGET')
        info=s['info']
        if self.live.spec.mode=='query_shape_tiling':
            shadow,metrics=s['paired']
            if not metrics['changed']:
                self.live.stats.record('NO_TILING_DELTA',metrics=metrics)
                return out
            self.produced['mla_swa']+=1
            if info[-1]:
                metrics.update(source=_hash(out),used=_hash(shadow))
            self.live.pending=dict(info=info,metrics=metrics,source=out,private=shadow,
                                   read=None,step=self.live.steps)
            return shadow
        parts=[s['parts'][r] for r in sorted(s['parts'])]
        for part in parts:
            self.produced[part['producer']]+=1
        if not s['outputs']:
            self.live.stats.record('NO_ELIGIBLE_REPLAY')
            return out
        shadow=out.clone()
        changed=0
        for row,(before,after) in s['outputs'].items():
            require(torch.equal(out[row],before),'MASS_WRITEBACK')
            shadow[row].copy_(after)
            changed+=s['parts'][row]['replay_to_native']['count']
        metrics=dict(changed=changed,changed_rows=len(s['outputs']))
        if info[-1]:
            rows=sorted(s['outputs'])
            require((out.view(torch.int16)!=shadow.view(torch.int16)).flatten(1).any(dim=1)
                    .nonzero().flatten().cpu().tolist()==rows,'MASS_NON_TARGET')
            metrics.update(rows=parts,source=_hash(out),used=_hash(shadow),
                           spans=[[t.start,t.stop] for t in info[0]])
        self.live.pending=dict(info=info,metrics=metrics,source=out,private=shadow,
                               read=None,step=self.live.steps)
        return shadow

    def confirm(self,operand):
        p=self.live.pending
        require(p and p['step']==self.live.steps and p['read'] is None and
                p['info']==self.frame(len(operand)) and self.live.bound(),'MASS_EPOCH')
        if p['info'][-1]:
            require(p['metrics']['used']==_hash(operand) and
                    p['metrics']['source']==_hash(p['source']),'MASS_READER_BYTES')

    def physical_rows(self,info):
        return info[1]

    def consumed(self,reader,output):
        p=self.live.pending
        require(p and p['read'] is None and output.dtype==torch.bfloat16
                and output.shape[0]==self.physical_rows(p['info']), 'MASS_FIRST_READER')
        p['read']=(reader,output)
        if p['info'][-1]:
            p['metrics'].update(reader=reader,after=_hash(output))

    def project(self,operand,projection):
        p=self.live.pending
        from .quant import same
        require(p and p['read'] and same(operand,p['read'][1]),'MASS_PROJECT_INPUT')
        if p['info'][-1]:
            require(_hash(operand)==p['metrics']['after'] and _hash(p['source'])==p['metrics']['source'],
                    'MASS_PROJECT_BYTES')
            p['metrics']['projection']=projection
        if self.live.spec.mode=='query_shape_tiling':
            self.tiling=dict(p['metrics'],reader=p['read'][0],projection=projection)
        self.routes[p['read'][0]]+=1
        self.record_read(p['info'],len(operand),operand,p['metrics'],p['metrics'].get('source'))
        self.live.pending=None
