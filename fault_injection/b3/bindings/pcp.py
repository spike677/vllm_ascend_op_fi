"""Private destination index for one eager PCP prefill, after the real all-gather."""
import ast
import inspect
import textwrap
import threading
import torch
from ..quant_squeeze_v2 import require
from .guards import GuardedBinding, consensus
from ..service_admission import location_identity


def padding_mask(mask, local, total, gather):
    """MoE may already publish the global rank-major bitmap (PCPManager)."""
    require(mask.ndim == 1 and mask.dtype == torch.bool and local > 0 and total>local and total%local==0
            and len(mask) in (local,total), 'PCP_PADDING_LAYOUT')
    if len(mask) == total:
        return mask, 'global'
    joined = gather(mask.int().contiguous(),dim=0).bool()
    require(joined.shape == (total,), 'PCP_PADDING_GROUP')
    return joined, 'local'


def redirect(index, mask, rows, valid):
    require(index.ndim == mask.ndim == 1 and mask.dtype == torch.bool and index.dtype == torch.int64
            and 1 < valid <= len(index) and len(rows) == len(mask) and rows.ndim >= 2
            and rows.device == mask.device == index.device and rows.dtype == torch.bfloat16,
            'PCP_RESTORE_LAYOUT')
    values = index[:valid].tolist()
    padding = mask.tolist()
    require(len(set(values)) == valid and all(0 <= r < len(padding) and not padding[r] for r in values),
            'PCP_RESTORE_INDEX')
    if not any(padding):
        return None
    pad = padding.index(True)
    private = index.clone()
    private[valid-1] = pad
    # Padding may contain arbitrary data. Initialize only a private destination.
    buffer = rows.clone()
    buffer[pad].zero_()
    return private, buffer, pad


def validate(manager):
    fn = manager.restore_hidden_states
    require(getattr(fn,'__func__',None) is type(manager).restore_hidden_states
            and tuple(inspect.signature(fn).parameters) == ('hidden_states',)
            and manager.pcp_world_size > 1, 'PCP_RESTORE_ABI')
    for cls in type(manager).__mro__:
        f = vars(cls).get('restore_hidden_states')
        if f is None:
            continue
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        statements = [ast.unparse(n) for n in tree.body[0].body]
        if statements[-2:] == ['gathered = get_pcp_group().all_gather(hidden_states, dim=0)',
                              'return gathered[self._hidden_restore_idx]']:
            return
        require(any('super().restore_hidden_states(hidden_states.contiguous())' in n for n in statements),
                'PCP_RESTORE_FUSED')
    raise ValueError('PCP_RESTORE_READER')


def candidate(runner,identity,role):
    m = runner.pcp_manager
    validate(m)
    tp=identity['tp']
    cp=identity['pcp_group']
    require(len(tp)==len(set(tp)) and len(cp)==len(set(cp))==m.pcp_world_size
            and set(tp).intersection(cp)=={identity['rank']},
            'PCP_GROUP_DRIFT')
    site = 'pcp_manager'
    facts = PCP.operands(m)
    witness = location_identity(identity,site,PCP.__name__,dict(pcp=cp,tp=tp),facts)
    return dict(site=site,method=PCP.__name__,role=role.key,branch='pcp_restore',
                dispatch=dict(reader='gathered[restore_idx]',pp=1,pcp=m.pcp_world_size,tp=len(tp)),witness=witness),m,PCP


class PCP(GuardedBinding):
    runner_site = True

    def __init__(self,runner,module,ops,spec,*,measure=False):
        self._init_schedule(runner,module,ops,spec,measure)
        self.last = self.largest = None

    @staticmethod
    def operands(module):
        return dict(pcp=module.pcp_world_size,manager=id(module))

    def bound(self):
        return self.runner.pcp_manager is self.module

    def attach(self):
        from vllm.distributed.parallel_state import get_pcp_group
        group = get_pcp_group()
        require(self.bound() and len(set(group.ranks)) == self.module.pcp_world_size, 'PCP_OWNER')
        validate(self.module)
        self.group = group
        try:
            self._bind(self.module,'restore_hidden_states',self.restore)
            self._bind(group,'all_gather',self.gather)
        except BaseException:
            self.detach()
            raise

    def restore(self,base,hidden_states):
        m = self.module
        index = backup = mask = None
        def stage():
            nonlocal index,backup,mask
            g, local = m._global_batch, m._local_batch
            if (g is None or local is None or g.num_reqs < 1 or g.num_tokens < 2 or
                    m._hidden_restore_idx is None):
                return None
            require(self.thread is None and self.bound(), 'PCP_BUSY')
            index = m._hidden_restore_idx
            backup = index.clone()
            mask = local.is_padding
            require(mask.ndim==1 and mask.dtype==torch.bool,'PCP_PADDING_LAYOUT')
            return g.num_tokens,len(hidden_states),len(mask),g.num_reqs
        plan = consensus(self.group,stage,'PCP_PLAN')[0]
        if plan is None:
            return base(hidden_states)
        self.thread = threading.get_ident()
        self.pending = dict(n=plan[0],index=index,mask=mask)
        try:
            out = base(hidden_states)
            self.steps += 1
            f = self.pending
            require(f.get('gathered'), 'PCP_ALL_GATHER_UNSEEN')
            if 'private' in f:
                require(m._hidden_restore_idx is f['private'] and torch.equal(out[:f['n']],f['expected']),
                        'PCP_RESTORE_CONSUMER')
                self.max_consumed_reqs=max(self.max_consumed_reqs,plan[3])
                self.stats.record('CHANGED' if f['changed'] else 'SAME_VALUE')
                self.completed += 1
                self.last = dict(num_reqs=plan[3],valid=f['n'],destination=f['n']-1,source=int(index[f['n']-1]),
                                 padding=f['pad'],bitmap=f['bitmap'],rows=f['rows'],
                                 initialized=True,consumed=True,restored=False)
            return out
        finally:
            m._hidden_restore_idx = index
            self.thread = self.pending = None
            require(torch.equal(index,backup),'PCP_RESTORE_DRIFT')
            if self.last:
                self.last['restored'] = True
                if not self.largest or self.last['num_reqs']>self.largest['num_reqs']:
                    self.largest=self.last.copy()

    def gather(self,base,*args,**kwargs):
        rows = base(*args,**kwargs)
        if self.thread != threading.get_ident():
            return rows
        f = self.pending
        def bitmap():
            hidden_states = args[0] if args else kwargs['input_']
            require(kwargs.get('dim',-1)==0 and not f.get('gathered') and
                    rows.shape[1:] == hidden_states.shape[1:] and len(rows)==self.module.pcp_world_size*len(hidden_states),
                    'PCP_GATHER_LAYOUT')
            f['gathered'] = True
            f['rows'] = len(rows)
            return f['mask'].tolist()

        parts = consensus(self.group,bitmap,'PCP_BITMAP',equal=False)
        change = None
        def proposal():
            nonlocal change
            def join(_,dim):
                return torch.tensor([v for part in parts for v in part],device=rows.device,dtype=torch.bool)
            mask, f['bitmap'] = padding_mask(f['mask'],len(rows)//len(parts),len(rows),join)
            change = redirect(f['index'],mask,rows,f['n'])
            if change is None:
                return None
            private, buffer, pad = change
            expected = buffer[private[:f['n']]]
            f.update(pad=pad,expected=expected,
                     changed=not torch.equal(expected[-1],rows[int(f['index'][f['n']-1])]))
            return pad, f['index'][:f['n']].tolist()
        consensus(self.group,proposal,'PCP_RESTORE_PROPOSAL')
        if change is None:
            return rows
        private,buffer,_ = change
        self.module._hidden_restore_idx = f['private'] = private
        return buffer

    def report(self):
        return dict(super().report(),pcp=self.last,pcp_largest=self.largest)
