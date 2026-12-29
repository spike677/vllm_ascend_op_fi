"""Owner-local persistent edits inside a drained, prebound expert scope.

This is the physical primitive, not a Worker method or a recovery policy.
The surrounding transaction must check authority, ownership, all-rank
readiness and the selected recovery method before install. A failed write
is terminal for this object. It cannot be replayed to obtain a receipt.
"""
from collections import Counter
from dataclasses import replace
from hashlib import sha256

from .environment import fingerprint
from .service_expert_domain import check_owner_ranges, owner_domains, storage_proof, proposal_spec, verify_sizes
from .service_expert_ownership import natural, require
from .service_projection_binding import slot_layout


def _protected(domains, fields, *, codes):
    """Hash weights and auxiliaries once per store, without keeping a copy."""
    from .service_reload_evidence import bytes_of
    scales={key for d in domains for key in (*d.scales,*d.views)}
    weights={key for d in domains for key in d.weights}
    if codes:
        # The physical weights and their known views are the writers.
        # Scale mirrors, biases, offsets and the placement remain protected.
        written=weights|{k for d in domains for k in d.views}
    else:
        written=scales
    return {k:bytes_of(v,expert_weight=k in weights) for k,v in fields.items()
            if k not in written and v.numel()}


def _readback(domain, fields, payload_limit):
    """Read actual slot words. Do not apply gain again to an installed value."""
    import torch
    actual={k:sha256() for k in domain.scales}
    for _,_,views in domain.scale_views(fields,payload_limit=payload_limit):
        for key,value in views.items():
            actual[key].update(value.detach().cpu().view(torch.uint8).numpy())
    return {k:h.hexdigest() for k,h in actual.items()}


class _BoundWrite:
    """One local layer, with the two writer sets checked together.

    Bindings and hashes only. The surrounding scope must preflight every
    layer before the first mutation. No recovery bytes live here.
    """

    def __init__(self, pin, slot, *, encoding, payload_limit, proposal,
                 name='b3.row21.weight_scale_corruption'):
        require(type(payload_limit) is int and 0<payload_limit<=65536,'EP_SCALE_PAYLOAD')
        require(proposal['layer']==pin.layer==slot['layer'] and natural(pin.layer)
                and pin.role=='experts' and proposal['physical_ids']==slot['physical_ids']
                and len(slot['physical_ids'])==slot['slots'],'EP_SCALE_PLACEMENT')
        verify_sizes(slot)
        require(len(set(slot['physical_ids']))==slot['slots']
                and all(map(natural,slot['physical_ids'])) and all(map(natural,proposal['physical_ids'])),
                'EP_SCALE_SLOTS')
        self.pin=pin
        self.limit=payload_limit
        self.spec,self.bits=proposal_spec(name,encoding)
        require(self.spec.mode==self.mode,'EP_FIELD_MODE')
        self.unchanged_blocks=0
        self.deltas={}
        groups=None
        if encoding=='W8A8_DYNAMIC':
            from .service_expert_w8 import describe
            groups=describe(pin)
        require((slot['storage_form']=='packed_w4')==(groups is None),'EP_SCALE_ENCODING')
        self.domains=owner_domains(slot['storage_form'],slot['slots'],slot['hidden'],
                                   slot['intermediate'],groups)
        self.fields={k:v for k,v,_ in pin.pointers}
        require(storage_proof(self.domains,self.fields)==slot['operands'],'EP_SCALE_STORAGE')
        self.proposal=fingerprint(proposal['fields'])
        self.phase='unverified'
        self.attempted=0
        self.written=0
        self._layouts()
        self.protected=self._protected()
        self.expected=self._inspect()
        self.phase='ready'

    def _protected(self):
        return fingerprint(_protected(self.domains,self.fields,codes=self.mode=='weight'))

    def _layouts(self, counts=None):
        pointers=[]
        for k,t,old in self.pin.pointers:
            now=slot_layout(k,t)
            n=counts.get(old[:2],0) if counts else 0
            # A list of views of one backing may share the version counter.
            expected=old if old[-1] is None else (*old[:-1],old[-1]+n)
            require(self.fields[k] is t and now==expected,'EP_SCALE_VERSION')
            pointers.append((k,t,now))
        return replace(self.pin,pointers=tuple(pointers)) if counts else self.pin

    def precommit(self):
        require(self.phase=='ready' and self.attempted==0,'EP_SCALE_STATE')
        self._layouts()
        require(self._protected()==self.protected,'EP_SCALE_PROTECTED')
        require(self._inspect()==self.expected,'EP_SCALE_EXPECTATION')

    def install(self):
        self.precommit()
        self.phase='applying'
        try:
            counts=self._apply()
            self.pin=self._layouts(counts)
            self.delta_link=fingerprint(self.deltas)
            self.phase='applied'
            return self.verify()
        except BaseException:
            self.phase='uncertain'
            raise

    def verify(self):
        require(self.phase=='applied','EP_SCALE_STATE')
        try:
            self._layouts()
            require(fingerprint(self.expected)==self.proposal,'EP_SCALE_EXPECTATION')
            require(fingerprint(self.deltas)==self.delta_link,'EP_DELTA_STALE')
            require(self._protected()==self.protected,'EP_SCALE_PROTECTED')
            return dict(layer=self.pin.layer,proposal=self.proposal,protected=self.protected,
                        slot_deltas={k:list(v) if v is not None else None
                                     for k,v in self.deltas.items()},
                        actual_consumption=None,recovery_proven=False,**self._verify_fields())
        except BaseException:
            self.phase='uncertain'
            raise

SCALE_NAME='b3.row21.weight_scale_corruption'


class ScaleWrite(_BoundWrite):
    mode='weight_scale'

    def _inspect(self):
        fields={d.projection:d.inspect_scales(self.fields,gain=self.spec.gain,payload_limit=self.limit)
                for d in self.domains}
        require(fingerprint(fields)==self.proposal,'EP_SCALE_STALE')
        return fields

    def _apply(self):
        import torch
        counts=Counter()
        for d in self.domains:
            for _slot,views,_source,target in d.scale_parts(self.fields,gain=self.spec.gain,payload_limit=self.limit):
                for k,t in views.items():
                    # Include the attempted region even if copy raises after
                    # a partial transfer. Never retry or infer no-write.
                    # CPU source views may alias the writer. Count byte-exact
                    # element changes before copy, including encoded scales.
                    width=t.element_size()
                    diff=(_source[k].view(torch.uint8)!=target[k].view(torch.uint8))
                    self.deltas.setdefault(k,[]).append(int(diff.reshape(-1,width).any(1).sum()))
                    self.attempted+=1
                    t.copy_(target[k])
                    require(torch.equal(t.detach().cpu().view(torch.uint8),
                                        target[k].view(torch.uint8)), 'EP_SCALE_COPY')
                    counts[(str(t.device),t.untyped_storage().data_ptr())]+=1
                    self.written+=1
                del _source, target
        return counts

    def _verify_fields(self):
        total=0
        for d in self.domains:
            actual=_readback(d,self.fields,self.limit)
            planned=self.expected[d.projection]
            require(actual=={k:v['target'] for k,v in planned.items()},'EP_SCALE_READBACK')
            total+=sum(v['nbytes'] for v in planned.values())
        return dict(bytes_verified=total,slot_copies=self.written)


class CodeWrite(_BoundWrite):
    """Same binding and safety checks; a distinct storage transform."""
    mode='weight'

    def _inspect(self):
        from .service_expert_code_write import inspect
        require(self.limit==65536,'EP_CODE_BLOCK_BUDGET')
        return inspect(self)

    def _apply(self):
        from .service_expert_code_write import install
        return install(self)

    def _verify_fields(self):
        from .service_expert_code_write import verify
        return verify(self)


class OwnerWrites:
    """Physical work for *one* owner under an external exclusive transaction.

    The group digest binds this owner to all other proposals from the same
    operation. It conveys no permission and does not establish quiescence.
    Keep failed objects for diagnosis; never release traffic or retry here.
    """
    def __init__(self,cache,runner,identity,epoch,*,expected,proposal,operation,
                 payload_limit,group,layers=None,name=SCALE_NAME):
        self.cache,self.runner,self.identity,self.epoch=cache,runner,identity,epoch
        self.phase='preparing'
        self.work=[]
        self.operation=operation
        self.rank=identity['rank']
        self.boot=identity['boot']
        self.binding=expected['binding']
        self.inventory=expected['sha256']
        self.proposal=proposal['sha256']
        self.group=group.digest
        self._review=group
        self.prepared=self.ballot=self.readback=None
        group.check(identity,self.operation,self.proposal)
        require(fingerprint({k:v for k,v in proposal.items() if k!='sha256'})==self.proposal
                and fingerprint({k:v for k,v in expected.items() if k!='sha256'})==self.inventory,
                'EP_SCALE_PROPOSAL_DIGEST')
        observed=self._live(before=True)
        require(observed['sha256']==self.inventory,'EP_SCALE_PLACEMENT')
        spec,_=proposal_spec(name,expected['encoding'])
        require(group.name==name,'EP_GROUP_MODE')
        writer=CodeWrite if spec.mode=='weight' else ScaleWrite
        declared={r['layer']:r for r in expected['layers']}
        selected=list(declared) if layers is None else layers
        require(type(selected) in (tuple,list) and selected and all(map(natural,selected))
                and list(selected)==sorted(set(selected)) and set(selected)<=set(declared)
                and list(selected)==[r['layer'] for r in proposal['records']]
                and proposal['all_expert_layers'] is (layers is None),'EP_SCALE_SELECTION')
        require(proposal['name']==name and proposal['mode']==spec.mode
                and type(proposal['gain']) is type(spec.gain) and proposal['gain']==spec.gain
                and proposal['version']==spec.version and proposal['operation']==operation
                and proposal['run']==identity['replica']['run'] and proposal['rank']==self.rank
                and proposal['boot']==self.boot and proposal['binding']==self.binding
                and proposal['inventory']==self.inventory and proposal['manifest']==cache.digest
                and proposal['encoding']==expected['encoding'] and proposal['write_authorized'] is False
                and proposal['actual_consumption'] is None,'EP_SCALE_PROPOSAL_IDENTITY')
        self.placement=fingerprint(observed['layers'])
        for r in proposal['records']:
            key='experts',r['layer']
            require(cache.aliases.get(key)=={key},'EP_SCALE_SHARED')
            self.work.append(writer(cache.pins[key],declared[r['layer']],name=name,
                                    encoding=expected['encoding'],payload_limit=payload_limit,proposal=r))
        check_owner_ranges(cache,selected,spec.mode)
        self.by_layer={w.pin.layer:w for w in self.work}
        self.phase='ready'

    def observe(self, layer, module, role, weights, scales, *, fused, mega=False, bias=None):
        """Match an actual grouped operation to the fields at last readback.

        W4 passes the base tensors only after ScaleRead has checked the
        exact call including the unsqueezed scale or the fused bias.
        W8 passes the actual operand lists. A verified physical read is
        not evidence for any particular routed row or expert slot.
        """
        from .service_projection_plan import UNITS
        require(self.phase=='applied' and self.ballot is not None and natural(layer)
                and layer in self.by_layer and role in ('w13','w2')
                and type(fused) is type(mega) is bool,'EP_READ_OWNER')
        change=self.by_layer[layer]
        pin=change.pin
        key=('experts',layer)
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        require(self.cache.pins.get(key) is pin and self.cache.aliases.get(key)=={key}
                and change.phase=='applied' and pin.methods[0] is module,
                'EP_READ_PIN')
        pin.check_live(self.cache.model,self.cache.prefix)
        domain,=(d for d in change.domains if d.projection==role)
        if domain.group is None:
            # The W4 gate can fuse activation, independently of whether
            # a W8 reader uses the encoded fused-scale representation.
            require(not mega and (not fused or role=='w13'),'EP_W4_READER')
            domain.check_call(change.fields,weights,scales,fused=False,bias=bias)
            branch='w4_swiglu' if fused else 'w4_gmm'
        else:
            domain.check_call(change.fields,weights,scales,fused=fused,mega=mega,bias=bias)
            branch='w8_mega' if mega else 'w8_fused' if fused else 'w8_gmm'
        expected=change.expected[role]
        operands=weights if change.mode=='weight' else scales
        # MegaMoE can expose N ordered slot views of one charged backing.
        # Reuse the checked names and pin metadata, never copy real payloads.
        writers={layout[:2]:name for name,_,layout in pin.pointers if name in expected}
        require(len(writers)==len(expected),'EP_READ_BACKING')
        fields=[]
        for arg in operands:
            base=(str(arg.device),arg.untyped_storage().data_ptr())
            require(base in writers,'EP_READ_UNWRITTEN')
            fields.append(writers[base])
        touched=tuple(dict.fromkeys(fields))
        require(touched,'EP_READ_EMPTY')
        return dict(layer=layer,rank=self.rank,role=role,branch=branch,
                    unit=UNITS[change.mode],source=change.proposal,owner_proposal=self.proposal,
                    decision=self.ballot,delta_link=change.delta_link,
                    writer_count=len(touched),arguments=len(fields),
                    receipt=fingerprint([(k,expected[k]['target']) for k in touched]),
                    eligible_rows=None,actual_consumption=None)

    def _live(self,*,before):
        from .service_expert_storage import bound_expert_slots
        view=self.cache.view(self.runner,self.identity,self.epoch)
        if before:
            require(view['binding']==self.binding,'EP_SCALE_BINDING')
        config=self.runner.vllm_config.model_config.hf_text_config
        return bound_expert_slots(self.cache,self.identity,view['binding'],config)

    def status(self):
        return dict(phase=self.phase,operation=self.operation,rank=self.rank,boot=self.boot,
                    binding=self.binding,proposal=self.proposal,group=self.group,
                    prepared=self.prepared,ballot=self.ballot,
                    attempted=sum(w.attempted for w in self.work),copies=sum(w.written for w in self.work),
                    recovery_required=any(w.attempted for w in self.work),recovery_proven=False,
                    actual_consumption=None)

    def _recheck(self):
        require(self._live(before=True)['sha256']==self.inventory,'EP_SCALE_PLACEMENT')
        for change in self.work:
            change.precommit()

    def precommit(self):
        """An idle or merely constructed owner cannot vote ready."""
        from uuid import uuid4
        require(self.phase=='ready' and self.prepared is None,'EP_SCALE_OWNER_STATE')
        try:
            self._recheck()
            self.prepared=fingerprint((self.group,self.rank,self.boot,self.proposal,
                                       [change.protected for change in self.work],uuid4().hex))
            return self.status()
        except BaseException:
            self.phase='rejected'
            raise

    def install(self, receipts):
        """Require the whole preparation round, then recheck the local fields.

        The external coordinator still owns authority, draining and recovery.
        A ballot establishes agreement only, never permission to serve.
        """
        require(self.phase=='ready','EP_SCALE_OWNER_STATE')
        try:
            require(self.prepared is not None,'EP_WRITE_NOT_PREPARED')
            proof=self._review.reconcile(receipts,phase='ready')
            require(proof['group']==self.group and
                    sum(r['rank']==self.rank and r['prepared']==self.prepared
                        for r in receipts)==1,'EP_WRITE_STALE_PREPARATION')
            self._recheck()
            self.ballot=proof['ballot']
        except BaseException:
            self.phase='rejected'
            raise
        self.phase='applying'
        try:
            for change in self.work:
                key='experts',change.pin.layer
                self.cache.check_generation(self.runner,self.identity,self.epoch)
                require(self.cache.pins.get(key) is change.pin and self.cache.aliases.get(key)=={key},
                        'EP_SCALE_PIN')
                change.pin.check_live(self.cache.model,self.cache.prefix)
                change.install()
                self.cache.pins[key]=change.pin
            self.phase='applied'
            result=self.verify()
            self.readback=fingerprint(result)
            return result
        except BaseException:
            self.phase='uncertain'
            raise

    def confirm(self, receipts):
        """A shared ballot covers intent. Match this owner's actual stored result too."""
        proof=self._review.reconcile(receipts,phase='applied')
        require(self.phase=='applied' and self.ballot is not None and self.ballot==proof['ballot']
                and self.readback is not None and
                [fingerprint(r) for r in receipts if r['rank']==self.rank]==[self.readback],
                'EP_COMMIT_LOCAL_READBACK')
        return proof

    def verify(self):
        require(self.phase=='applied','EP_SCALE_OWNER_STATE')
        try:
            observed=self._live(before=False)
            require(fingerprint(observed['layers'])==self.placement,'EP_SCALE_PLACEMENT')
            layers=[w.verify() for w in self.work]
            return dict(self.status(),layers=layers,applied_binding=observed['binding'])
        except BaseException:
            self.phase='uncertain'
            raise

# The original scale-only name is kept for imports of the earlier adapter.
OwnerScales = OwnerWrites


def read_originals(cache, runner, identity, epoch, *, expected, name, payload_limit=65536):
    """Hash the newly loaded packed stores and auxiliary words, without proposing a write."""
    from .service_expert_storage import bound_expert_slots
    from .service_reload_evidence import bytes_of

    def live():
        view=cache.view(runner,identity,epoch)
        report=bound_expert_slots(cache,identity,view['binding'],runner.vllm_config.model_config.hf_text_config)
        require(report==expected and report['encoding']=='W4A8_DYNAMIC' and report['layers']
                and view['binding']==expected['binding'],'EP_REBIND_PLACEMENT')
    live()
    spec,bits=proposal_spec(name,expected['encoding'])
    codes=spec.mode=='weight'
    require((codes and bits==4 or not codes and name==SCALE_NAME)
            and type(payload_limit) is int and 0<payload_limit<=65536,'EP_REBIND_MODE')
    records=[]
    for slot in expected['layers']:
        verify_sizes(slot)
        layer=slot['layer']
        require(slot['storage_form']=='packed_w4','EP_REBIND_FORMAT')
        pin=cache.pins['experts',layer]
        pin.check_live(cache.model,cache.prefix)
        domains=owner_domains(slot['storage_form'],slot['slots'],slot['hidden'],slot['intermediate'])
        fields={k:v for k,v,_ in pin.pointers}
        require(storage_proof(domains,fields)==slot['operands'],'EP_REBIND_STORAGE')
        targets={}
        for d in domains:
            if codes:
                values={k:bytes_of(fields[k],expert_weight=True) for k in d.weights}
                matched={k:dict(nbytes=v['nbytes'],sha256=v['sha256']) for k,v in values.items()}
            else:
                values=_readback(d,fields,payload_limit)
                matched={k:dict(nbytes=fields[k].numel()*fields[k].element_size(),sha256=v)
                         for k,v in values.items()}
            part=slot['operands'][d.projection]
            kind='weight' if codes else 'scale'
            require(len(matched)==part[kind+'_objects'] and
                    sum(v['nbytes'] for v in matched.values())==part[kind+'_bytes'],'EP_REBIND_BYTES')
            targets[d.projection]=matched
        protected=fingerprint(_protected(domains,fields,codes=codes))
        pin.check_live(cache.model,cache.prefix)
        records.append(dict(layer=layer,physical_ids=list(slot['physical_ids']),
                            fields=targets,protected=protected))
    live()
    return records
