"""Undo journal for a drained set of distinct, prebound INT8 projections."""
from dataclasses import replace
from time import monotonic_ns

import torch

from .environment import fingerprint
from .service_projection import PersistentOperands, require
from .service_projection_binding import layout
from .service_persistent_plan import check_write_scope
from .service_snapshot_budget import BUDGET, OBJECT, Region, inventory, sample, fleet
from .service_projection_events import ProductionStep, validate_pair

STRATEGY='snapshot_with_readback'


def snapshot_paths(dispatch,mode):
    readers=dispatch['readers']
    if dispatch.get('reader_kind')=='independent_linear':
        paths={r['path'] for r in readers}
        require(mode in ('weight','weight_scale') and len(paths)==len(readers)>0 and
                all(r['adapter'] in ('single_dynamic_linear','packed_dynamic_linear')
                    for r in readers),'QMM_SINGLE_DOMAIN')
        return paths,set()
    if dispatch.get('reader_kind')=='w13_channel_pair':
        paths=set(dispatch['paths'])
        require(mode=='weight_scale' and len(paths)==len(dispatch['paths'])==1 and
                dispatch['field']=='w13_weight_scale','GROUP_W13_SCOPE')
        # Input shards differ. Only the final per-domain replacement is replicated.
        return paths,set()
    if dispatch.get('reader_kind')=='shared_a8_tp':
        up={r['gate'] for r in readers}
        down={r['down'] for r in readers}
        require(len(up)==len(down)==len(readers)>0 and up.isdisjoint(down),'QMM_SHARED_PATHS')
        return up|down,down if mode=='weight_scale' else set()
    paths={r[k] for r in readers for k in ('qkv','index','weight','index_weight') if k in r}
    indices={r[k] for r in readers for k in ('index','index_weight') if k in r}
    require(indices,'QMM_SET_INDEX_PATHS')
    return paths,indices


def snapshot_fields(dispatch,mode):
    paths,indices=snapshot_paths(dispatch,mode)
    if 'float_format' in dispatch:
        from .bindings.registry import FLOAT_FORMATS
        fields=set(dispatch['operand_fields'])
        required={p+'.'+mode for p in paths}
        optional={p+'.'+k for p in paths for k in (('_mxfp8_weight_buf',) if mode=='weight'
                  else ('_mxfp8_scale_buf','weight_scale_fp32'))}
        require(dispatch['float_format'] in FLOAT_FORMATS and dispatch['reader_kind']=='independent_linear'
                and required<=fields<=required|optional,'A5_FIELDS')
        return paths,indices,fields,optional
    grouped=dispatch.get('reader_kind')=='w13_channel_pair'
    field='w13_weight_scale' if grouped else mode
    fields={p+'.'+field for p in paths}
    optional={p+'.weight_scale_fp32' for p in paths} if mode=='weight_scale' and not grouped else set()
    if dispatch.get('reader_kind')=='shared_a8_tp':
        fields.update(optional)
    if dispatch.get('reader_kind')=='independent_linear':
        fields.update(optional)
    return paths,indices,fields,optional


class SnapshotSet:
    """A rank-local undo set. The owning transition collects every rank's vote."""
    operand_class=PersistentOperands
    scale_encoding=None

    def __init__(self,target,spec,replica_role,*,budget=None):
        inv=target.inventory
        self.scope=target.scope
        self.cache=inv.cache
        self.spec=spec
        self.limit=BUDGET[spec.mode] if budget is None else budget
        require(type(self.limit) is int and 0<self.limit<=BUDGET[spec.mode],'QMM_SET_BUDGET')
        self.total=0
        self.entries={}
        self.indices=set()
        self.saved={}
        self.during={}
        self.restored=[]
        self.active=False
        self.closed=False
        self.attempted=[]
        inv.current(self.scope)
        seen=set()
        writers=set()
        readback={}
        regions=[]
        devices=set()
        for path,owners in self.scope.physical:
            require(len(owners)==1,'QMM_SEPARATE_WRITER')
            role,layer,split=owners[0]
            key=(role,layer)
            pin=self.cache.pins[key]
            require(split is None and pin.path==path and path not in self.entries and
                    self.cache.aliases[key]=={key},'QMM_SET_ALIAS')
            if role==replica_role:
                self.indices.add(path)
            item=self.operand_class(pin.methods[0],spec)
            fields=item.operands()
            require(not hasattr(item.module,'scale_bias') or item.module.scale_bias is None,
                    'QMM_UNREVIEWED_DERIVATIVE')
            for label,t,desc in pin.pointers:
                require(desc==layout(t) and desc[:2] not in seen,'QMM_SET_ALIAS')
                seen.add(desc[:2])
                readback[path+'.'+label]=desc[2]
                if label in fields:
                    writers.add((key,label))
                    require(fields.pop(label) is t and not t.requires_grad and t.is_contiguous()
                            and t.storage_offset()==0 and desc[2]==t.numel()*t.element_size(),
                            'QMM_SET_LAYOUT')
                    self.total+=desc[2]
                    devices.add(t.device)
                    regions.append(Region(path+'.'+label,desc[:2],desc[2],
                                          self.scale_encoding or str(t.dtype).removeprefix('torch.'),spec.mode,
                                          backing=desc[2]))
            require(not fields,'QMM_UNPINNED_OPERAND')
            self.entries[path]=(key,item)
        check_write_scope(self.cache.pins,writers)
        self.shared=replica_role=='shared_down'
        if self.shared:
            dispatch=target.facts['dispatch']
            require(dispatch.get('reader_kind')=='shared_a8_tp','QMM_SHARED_DOMAIN')
            paths,replicas=snapshot_paths(dispatch,spec.mode)
            require(paths==set(self.entries) and self.indices=={r['down'] for r in dispatch['readers']},
                    'QMM_SHARED_TARGET')
            self.indices=replicas
        grouped=self.scale_encoding=='fp32_in_int64'
        if grouped:
            paths,_=snapshot_paths(target.facts['dispatch'],spec.mode)
            require(paths==set(self.entries) and not self.indices and not self.shared,
                    'GROUP_W13_TARGET')
        independent=getattr(target,'facts',{}).get('dispatch',{}).get('reader_kind')=='independent_linear'
        if independent:
            paths,_,all_fields,_=snapshot_fields(target.facts['dispatch'],spec.mode)
            require(paths==set(self.entries) and not self.indices and not self.shared and
                    all_fields=={r.label for r in regions},'QMM_SINGLE_DOMAIN')
        require((self.indices or self.shared or grouped or independent) and regions and len(devices)==1,'QMM_SET_BUDGET')
        self.budget=inventory(regions,spec.mode,(OBJECT[spec.mode],self.limit))
        require(self.budget['within_scope'] and self.total==self.budget['resident_bytes'],
                'QMM_SET_BUDGET '+str(self.budget['gaps'][:1]))
        self.budget['readback_bytes']=readback
        self.device,=devices
        self.rank=inv.identity['rank']
        self.boot=inv.epoch
        self.fields={r.label:dict(bytes=r.size,encoding=r.encoding) for r in regions}
        self.capacity=self.operation=self.approved=self.reserved=None
        self.copy_start=self.copy_end=None
        self.can_install=False

    def measure(self,phase,op):
        from .service_snapshot_ballot import grant_inputs
        require(op and phase in ('budget','reserved') and not self.attempted and not self.closed,
                'QMM_BARRIER_STATE')
        pre=phase=='budget'
        if pre:
            require(self.operation is None and not self.saved,'QMM_BARRIER_REPEAT')
        else:
            require(self.operation==op and self.copy_end is not None and not self.reserved
                    and self.saved.keys()==self.fields.keys(),'QMM_BARRIER_MISSING')
        for key,item in self.entries.values():
            self.cache.pins[key].check_live(self.cache.model,self.cache.prefix)
            if not pre:
                item.check_owner()
        cap=dict(sample(self.budget,self.device),at_ns=monotonic_ns(),boot=self.boot,rank=self.rank)
        demand=grant_inputs(op,self.rank,self.boot,self.scope.ticket,self.spec.mode,cap,self.fields)
        if pre:
            self.capacity=cap
            self.operation=op
            self.proposed=fingerprint(demand)
        else:
            self.reserved=fingerprint(demand)
        return dict(demand=demand,allocated=sum(x['nbytes'] for x in self.saved.values()))

    def approve(self,phase,op,vote):
        require(self.operation==op and vote and not self.closed and not self.attempted,
                'QMM_BARRIER_OPERATION')
        if phase=='drained':
            require(not self.approved and vote==self.proposed,'QMM_BARRIER_VOTE')
            self.approved=vote
        else:
            require(phase=='applied' and not self.can_install and vote==self.reserved
                    and self.copy_end is not None,'QMM_BARRIER_REMAINING')
            self.can_install=True

    def discard(self):
        require(not self.attempted and not self.active,'QMM_BARRIER_WRITTEN')
        for _,item in self.entries.values():
            require(not item.changes and not item.sealed,'QMM_BARRIER_MUTATED')
            item.prepared=[]
        self.saved.clear()
        self.closed=True

    def capture(self):
        require(self.approved and self.copy_start is None and not self.saved and not self.closed,
                'QMM_BARRIER_NOT_APPROVED')
        self.copy_start=monotonic_ns()
        try:
            for path,(key,item) in self.entries.items():
                self.cache.pins[key].check_live(self.cache.model,self.cache.prefix)
                item.prepare()
                for label,snap in zip(item.operands(),item.prepared,strict=True):
                    self.saved[path+'.'+label]=dict(nbytes=snap.size,sha256=snap.before_sha256)
            require(sum(x['nbytes'] for x in self.saved.values())==self.total,'QMM_SET_BYTES')
            self.copy_end=monotonic_ns()
        except Exception:
            self.discard()
            raise

    def prepared(self):
        require(self.copy_end is not None and not self.closed,'QMM_BARRIER_COPY')
        return dict(strategy=STRATEGY,scope=self.scope.ticket,paths=len(self.entries),
                    limit=self.limit,bytes=self.total,before=self.saved.copy(),capacity=self.capacity,
                    approved=self.approved,copy_start=self.copy_start,copy_end=self.copy_end)

    def _accept_copies(self,key,changed,*,interrupted=False):
        # Only our own verified copy_ may advance a version counter. Direct
        # physical NZ transfers do not use copy_ and do not bump that counter.
        pin=self.cache.pins[key]
        pointers=[]
        for label,t,old in pin.pointers:
            now=layout(t)
            advance=id(t) in changed and old[-1] is not None
            expect=old[:-1]+(old[-1]+1,) if advance else old
            require(now==expect or (interrupted and now==old),'QMM_COPY_GENERATION')
            pointers.append((label,t,now))
        self.cache.pins[key]=replace(pin,pointers=tuple(pointers))

    def _copies(self,item):
        return {id(s.tensor) for s in item.changes if self.spec.mode=='weight_scale' or s.cpu}

    def install(self):
        require(self.can_install and not self.closed and not self.attempted,'QMM_SET_STATE')
        for key,item in self.entries.values():
            self.cache.pins[key].check_live(self.cache.model,self.cache.prefix)
            item.before_write()
        for path,(key,item) in self.entries.items():
            self.attempted.append(path)
            try:
                item.install()
            except Exception:
                # A failed copy may or may not have reached the destination.
                # Keep the undo either way and recheck ownership before rollback.
                self._accept_copies(key,self._copies(item),interrupted=True)
                raise
            self._accept_copies(key,self._copies(item))
            for label,digest,count in zip(item.operands(),item.sealed,item.changed,strict=True):
                field=path+'.'+label
                require(count>0 and self.saved[field]['sha256']!=digest,'QMM_SET_UNCHANGED')
                self.during[field]=dict(sha256=digest,elements=count)
        require(self.during.keys()==self.saved.keys(),'QMM_SET_INCOMPLETE')
        self.active=True

    def evidence(self):
        index={field:v for field,v in self.during.items() if field.rsplit('.',1)[0] in self.indices}
        return dict(strategy=STRATEGY,scope=self.scope.ticket,writes=len(self.during),
                    active=self.active,modified=self.during,**(
                        dict(down_scale_sha256=fingerprint(index) if index else None) if self.shared
                        else dict(index_sha256=fingerprint(index))))

    def reader(self,path,module):
        require(self.active and not self.closed,'QMM_SET_NOT_ACTIVE')
        _,item=self.entries[path]
        require(item.module is module and item.sealed,'QMM_SET_READER')
        item.check_owner()

    def _readback(self,snap):
        if self.spec.mode=='weight' and not snap.cpu:
            snap.witness.restored()
        else:
            raw=lambda x:x.detach().contiguous().view(torch.uint8).cpu()
            require(torch.equal(raw(snap.tensor),raw(snap.saved)),'QMM_SET_BYTE_COMPARISON')

    def restore(self):
        require(not self.closed,'QMM_SET_CLOSED')
        self.active=False
        # Refuse a known-bad undo image before touching an earlier healthy region.
        for path in self.attempted:
            self.entries[path][1].verify_undo()
        for path in reversed(self.attempted):
            key,item=self.entries[path]
            self.cache.pins[key].check_live(self.cache.model,self.cache.prefix)
            changed=self._copies(item)
            snapshots=tuple(item.changes)
            labels=list(item.operands())[:len(snapshots)]
            item.restore()
            self._accept_copies(key,changed)
            for label,proof,snap in zip(reversed(labels),item.restored,reversed(snapshots),strict=True):
                self._readback(snap)
                field=path+'.'+label
                require(proof['before_sha256']==proof['restored_sha256']==self.saved[field]['sha256']
                        and proof['bytes']==self.saved[field]['nbytes'],'QMM_SET_RESTORE')
                self.restored.append(dict(field=field,byte_equal=True,**proof))
        self.closed=True


class PersistentStep(ProductionStep):
    """No activation edits. Count only real QMM reads of the resident operands."""
    units=('persistent_weight','persistent_scale')
    retain_input=True

    def __init__(self,spec,modules,lease):
        require(isinstance(lease,SnapshotSet) and lease.spec is spec and
                lease.active and set(lease.entries)==set(modules),'QMM_SET_NOT_ACTIVE')
        self.lease=lease
        super().__init__(spec,modules)

    def _transform(self,source,raw,spans):
        validate_pair(source,raw,spans)
        return raw[0],raw[1],None

    def _deliver(self,p,rows,obj,op,args,kwargs):
        path,=(path for path in p.pending if self.targets[path][0] is obj)
        self.lease.reader(path,obj)
        # The parent has checked x2, scale, the valid spans and live pair.
        value=op(*args,**kwargs)
        self.lease.reader(path,obj)
        counts=tuple(min(rows,r.stop)-r.start for r in p.spans if rows>r.start)
        return value,counts

    def _statistics(self,counts):
        require(counts and min(counts)>0,'QMM_NO_VALID_READER')
        self.events['persistent_reads']+=1
        self.events['persistent_rows']+=sum(counts)
        # No dynamic packet bytes changed. This is a separate hit counter.
        return sum(counts),0

def check_group(mode,sites,prepared,applied=None,*,placement=None):
    """Compare originals and modified replicas before allowing any request."""
    require(len(sites)==len(prepared)>1,'QMM_SET_MEMBERS')
    if applied is not None:
        require(len(applied)==len(sites),'QMM_SET_MISSING')
    votes=[]
    for rank,(site,row) in enumerate(zip(sites,prepared,strict=True)):
        dispatch=site['dispatch']
        paths,indices,fields,optional=snapshot_fields(dispatch,mode)
        grouped=dispatch.get('reader_kind')=='w13_channel_pair'
        if grouped:
            from .service_expert_w13 import ownership
            whole=ownership(dispatch,[s['rank'] for s in sites])
            require((whole is None)==(placement is None),'GROUP_W13_PLAN')
            if whole is not None:
                require(not placement.replicas() and tuple(whole['ep'])==placement.members
                        and tuple(map(tuple,whole['slots']))==placement.slots
                        and row['placement']==site['ownership']['placement']==placement.identity,
                        'GROUP_W13_LOCATION')
        else:
            require(placement is None,'GROUP_W13_UNEXPECTED')
        shared=dispatch.get('reader_kind')=='shared_a8_tp'
        undo=row['undo']
        before=undo['before']
        require(row['rank']==site['rank'] and undo['paths']==len(paths)
                and fields<=set(before)<=fields|optional
                and undo['strategy']==dispatch['recovery']==STRATEGY
                and undo['scope']==site['ticket']
                and 0<sum(x['nbytes'] for x in before.values())==undo['bytes']<=undo['limit']==BUDGET[mode]
                and all(x['nbytes']>0 and len(x['sha256'])==64 for x in before.values()),
                'QMM_SET_PREPARE')
        def replicated(records):
            return fingerprint({k:v for k,v in records.items() if k.rsplit('.',1)[0] in indices}) if indices else None
        tag='w13_scale_sha256' if grouped else 'down_scale_sha256' if shared else 'index_sha256'
        vote=[tag,sorted(before),replicated(before)]
        if applied is not None:
            record=applied[rank]
            proof=record['written']
            after=proof['modified']
            require(record['rank']==site['rank'] and proof['active'] is True
                    and proof['strategy']==STRATEGY and proof['scope']==site['ticket']
                    and after.keys()==before.keys() and proof['writes']==len(before)
                    and all(0<v['elements']<=before[k]['nbytes'] and len(v['sha256'])==64
                            and before[k]['sha256']!=v['sha256'] for k,v in after.items())
                    and proof[tag]==(fingerprint(after) if grouped else replicated(after)),'QMM_SET_APPLY')
            if grouped:
                require(all(v['elements']*8==before[k]['nbytes'] for k,v in after.items())
                        and proof['target_sha256']==next(iter(after.values()))['sha256'],
                        'GROUP_W13_APPLY')
            # A whole-expert owner holds a different set of rows. Verify
            # its own reserved target and local placement, never TP equality.
            if placement is None:
                vote.append(proof[tag])
            else:
                require(proof['placement']==placement.identity,'GROUP_W13_COMMIT_OWNER')
        votes.append(vote)
    require(all(vote==votes[0] for vote in votes),'QMM_SET_REPLICA')

def check_capacity(mode,sites,prepared,members):
    """The controller calls this after check_group, before the only commit."""
    from .service_snapshot_budget import transient, workspace
    require([r['rank'] for r in prepared]==[r['rank'] for r in sites]==list(members)
            and len(set(members))==len(members)>1,'QMM_BUDGET_ROSTER')
    receipts=[]
    for row,site in zip(prepared,sites,strict=True):
        undo=row['undo']
        cap=undo['capacity']
        inv=cap['inventory']
        sizes=[r['nbytes'] for r in undo['before'].values()]
        device=cap['device']
        require(inv['mode']==mode and inv['within_scope'] is True and not inv['aliases']
                and inv['logical']==inv['allocations']==len(sizes)
                and max(sizes)==inv['largest_bytes']<=inv['object_limit']==OBJECT[mode]
                and sum(sizes)==inv['resident_bytes']==undo['bytes']<=inv['rank_limit']==BUDGET[mode]
                and cap['temporary']==(workspace(inv) if 'readback_bytes' in inv else transient(mode,max(sizes)))
                and cap['host']=='local-instance' and isinstance(device,str)
                and device.startswith('npu:') and device[4:].isdecimal() and device=='npu:'+str(int(device[4:]))
                and row['boot']==cap['boot'] and row['rank']==cap['rank']
                and undo['scope']==site['ticket'],'QMM_BUDGET_BINDING')
        receipts.append(dict(cap,operation=row['operation']))
    require(len(set(r['device'] for r in receipts))==len(members),'QMM_BUDGET_SHARED_DEVICE')
    result=fleet(members,receipts)
    require(result['capacity_checked'],'QMM_SET_CAPACITY '+str(result['gaps'])[:100])
    return result
