"""A single explicitly selected gate/up scale table, sharded by output feature.

Only commitments leave the existing worker/controller transaction. The
per-expert local maxima are transient RPC inputs. No forward-time collective.
"""
from hashlib import sha256
import torch

from .environment import fingerprint
from .service_expert_encoding import channel_groups, peak_target, scale_floats, scale_words
from .service_projection import PersistentOperands, require
from .service_projection_snapshots import SnapshotSet


FIELD='w13_weight_scale'
KIND='w13_channel_pair'
DOMAIN='per_expert_per_projection_across_tp'


def check_sizes(dispatch,readback,tp):
    e=dispatch['experts']
    h=dispatch['hidden']
    c,rem=divmod(dispatch['intermediate'],tp)
    path,=dispatch['paths']
    require(dispatch['field']==FIELD and dispatch['domain']==DOMAIN and
            c>0 and e>0 and h>0 and not rem and c%4==h%8==0,'GROUP_W13_LAYOUT')
    sizes={'w13_weight':e*h*c,'w2_weight':e*c*h//2,
           FIELD:e*2*c*8,'w2_weight_scale':e*h*8,
           'w13_scale_bias':e*2*c*4,'w2_scale_bias':e*h*4}
    if 'protected_offsets' in dispatch:
        from .service_expert_storage import OFFSETS
        require(dispatch['protected_offsets']==list(OFFSETS),'GROUP_W13_OFFSETS')
        sizes.update(w13_weight_offset=e*2*c*4,w2_weight_offset=e*h*4)
    expected={path+'.'+k:v for k,v in sizes.items()}
    require(readback==expected,'GROUP_W13_READBACK')
    return set(expected)


def digest(t):
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def peaks(words):
    values=scale_floats(words)
    return channel_groups(values,gate_up=True).amax(-1).contiguous()


def unpack(rows,experts):
    require(type(rows) is list and len(rows)==2*experts and
            all(type(x) is int and 0<x<0x7f800000 for x in rows),'GROUP_W13_PEAK')
    return torch.tensor(rows,dtype=torch.int32).view(torch.float32).view(experts,2)


def collect(rows,members,op,blocks):
    """Bind the in-memory peaks to the drained generation, in TP order."""
    require(len(rows)==len(members)==len(blocks)>1 and len(set(members))==len(members)
            and bool(op),'GROUP_W13_MEMBERS')
    packets=[]
    for row,rank,block in zip(rows,members,blocks,strict=True):
        require(row['rank']==rank and row['operation']==op and row['stage']=='drained'
                and row['ok'] and row['peak_sha256']==digest(unpack(block,row['domains']//2))
                and row['domains']==len(block),'GROUP_W13_SOURCE')
        packets.append(dict(rank=rank,boot=row['boot'],scope=row['undo']['scope'],
                            peak_sha256=row['peak_sha256'],words=block))
    return dict(operation=op,packets=packets)


def basis(op,parties):
    return fingerprint(dict(operation=op,parties=[(r['rank'],r['boot'],r['scope'],
                                                   r['peak_sha256']) for r in parties]))


def check_agreement(op,held,reserved,members):
    require(len(held)==len(reserved)==len(members)>1,'GROUP_W13_VOTES')
    inputs=[]
    for r,rank in zip(held,members,strict=True):
        require(r['operation']==op and r['rank']==rank and r['stage']=='drained'
                and r['domains']>0 and len(r['peak_sha256'])==64,'GROUP_W13_PARTY')
        inputs.append(dict(rank=rank,boot=r['boot'],scope=r['undo']['scope'],
                           peak_sha256=r['peak_sha256']))
    key=basis(op,inputs)
    for r,rank in zip(reserved,members,strict=True):
        require(r['rank']==rank and r['operation']==op and r['stage']=='reserved'
                and r['basis']==key and r['domains']==held[0]['domains']
                and r['target_sha256']==reserved[0]['target_sha256']
                and len(r['target_sha256'])==64,'GROUP_W13_AGREEMENT')


class PairScale(PersistentOperands):
    reference=None
    expected=None

    def operands(self):
        return {FIELD:getattr(self.module,FIELD)}

    def local(self):
        snap,=self.prepared
        return peaks(snap.saved.detach().cpu())

    def bind_domain(self,packet,members,rank,op,boot,ticket):
        self.before_write()
        parts=packet['packets']
        require(packet['operation']==op and len(members)>1 and len(set(members))==len(members)
                and self.reference is None and rank in members
                and [r['rank'] for r in parts]==list(members)
                and len({r['boot'] for r in parts})==len(members)
                and len({r['scope'] for r in parts})==len(members),'GROUP_W13_ORDER')
        local=self.local()
        vectors=[]
        for r in parts:
            t=unpack(r['words'],len(local))
            require(digest(t)==r['peak_sha256'],'GROUP_W13_DIGEST')
            if r['rank']==rank:
                require(torch.equal(t,local) and r['boot']==boot and r['scope']==ticket,
                        'GROUP_W13_LOCAL')
            vectors.append(t)
        self.reference=torch.stack(vectors).amax(0)
        self.expected=digest(self._scale_target())
        return dict(basis=basis(op,parts),domains=local.numel(),target_sha256=self.expected)

    def _scale_target(self):
        words=self.operands()[FIELD]
        values=scale_floats(words.detach().cpu())
        if self.reference is None:
            # The first pass in prepare() validates the source before its clone.
            require(not getattr(self,'prepared',None),'GROUP_W13_NO_PEAK')
            channel_groups(values,gate_up=True)
            return None
        result=scale_words(peak_target(values,self.reference,gate_up=True,gain=self.spec.gain))
        require(self.expected is None or digest(result)==self.expected,'GROUP_W13_REFERENCE')
        return result

    def install(self):
        require(self.reference is not None and self.expected is not None,'GROUP_W13_NOT_READY')
        super().install()
        require(self.sealed==[self.expected] and self.changed==[self.prepared[0].size//8],
                'GROUP_W13_BYTES')


class Journal(SnapshotSet):
    operand_class=PairScale
    scale_encoding='fp32_in_int64'

    def __init__(self,target,spec):
        require(spec.mode=='weight_scale' and target.facts['dispatch'].get('reader_kind')==KIND,
                'GROUP_W13_CONTRACT')
        super().__init__(target,spec,None)
        self.members=tuple(target.inventory.identity['tp'])
        check_sizes(target.facts['dispatch'],self.budget['readback_bytes'],len(self.members))
        (_,self.pair),=self.entries.values()

    def proposal(self):
        local=self.pair.local()
        return dict(peak_sha256=digest(local),domains=local.numel(),
                    _local_maxima=local.view(torch.int32).flatten().tolist())

    def agree(self,packet):
        require(not self.closed and self.copy_end and not self.reserved,'GROUP_W13_PHASE')
        return self.pair.bind_domain(packet,self.members,self.rank,self.operation,self.boot,self.scope.ticket)

    def evidence(self):
        proof=super().evidence()
        del proof['index_sha256']
        return dict(proof,w13_scale_sha256=fingerprint(self.during),target_sha256=self.pair.expected)
