"""Owner-local scale application inside a drained, prebound expert scope.

This is the physical primitive, not a Worker method or a recovery policy.
The surrounding transaction must check authority, ownership, all-rank
readiness and the selected recovery method before install. A failed write
is terminal for this object. It cannot be replayed to obtain a receipt.
"""
from collections import Counter
from dataclasses import replace
from hashlib import sha256

from .environment import fingerprint
from .service_expert_domain import owner_domains, storage_proof, proposal_spec, verify_sizes
from .service_expert_ownership import natural, require
from .service_projection_binding import slot_layout


def _protected(domains, fields):
    """Hash weights and auxiliaries once per store, without keeping a copy."""
    from .service_reload_evidence import bytes_of
    scales={key for d in domains for key in (*d.scales,*d.views)}
    weights={key for d in domains for key in d.weights}
    return {k:bytes_of(v,expert_weight=k in weights) for k,v in fields.items()
            if k not in scales and v.numel()}


def _readback(domain, fields, payload_limit):
    """Read actual slot words. Do not apply gain again to an installed value."""
    import torch
    actual={k:sha256() for k in domain.scales}
    for _,_,views in domain.scale_views(fields,payload_limit=payload_limit):
        for key,value in views.items():
            actual[key].update(value.detach().cpu().view(torch.uint8).numpy())
    return {k:h.hexdigest() for k,h in actual.items()}


class ScaleWrite:
    """One local layer, with the two writer sets checked together.

    Bindings and hashes only. The surrounding scope must preflight every
    layer before the first mutation. No recovery bytes live here.
    """
    def __init__(self, pin, slot, *, encoding, payload_limit, proposal):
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
        self.spec,_=proposal_spec('b3.row21.weight_scale_corruption',encoding)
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
        self.protected=fingerprint(_protected(self.domains,self.fields))
        self.expected=self._inspect()
        self.phase='ready'

    def _inspect(self):
        fields={d.projection:d.inspect_scales(self.fields,gain=self.spec.gain,payload_limit=self.limit)
                for d in self.domains}
        require(fingerprint(fields)==self.proposal,'EP_SCALE_STALE')
        return fields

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
        require(fingerprint(_protected(self.domains,self.fields))==self.protected,'EP_SCALE_PROTECTED')
        require(self._inspect()==self.expected,'EP_SCALE_EXPECTATION')

    def install(self):
        import torch
        self.precommit()
        counts=Counter()
        self.phase='applying'
        try:
            for d in self.domains:
                for _slot,views,_source,target in d.scale_parts(self.fields,gain=self.spec.gain,payload_limit=self.limit):
                    for k,t in views.items():
                        # Include the attempted region even if copy raises after
                        # a partial transfer. Never retry or infer no-write.
                        self.attempted+=1
                        t.copy_(target[k])
                        require(torch.equal(t.detach().cpu().view(torch.uint8),
                                            target[k].view(torch.uint8)), 'EP_SCALE_COPY')
                        counts[(str(t.device),t.untyped_storage().data_ptr())]+=1
                        self.written+=1
                    del _source, target
            self.pin=self._layouts(counts)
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
            require(fingerprint(_protected(self.domains,self.fields))==self.protected,'EP_SCALE_PROTECTED')
            total=0
            for d in self.domains:
                actual=_readback(d,self.fields,self.limit)
                planned=self.expected[d.projection]
                require(actual=={k:v['target'] for k,v in planned.items()},'EP_SCALE_READBACK')
                total+=sum(v['nbytes'] for v in planned.values())
            return dict(layer=self.pin.layer,proposal=self.proposal,protected=self.protected,
                        bytes_verified=total,slot_copies=self.written,
                        actual_consumption=None,recovery_proven=False)
        except BaseException:
            self.phase='uncertain'
            raise

SCALE_NAME='b3.row21.weight_scale_corruption'


class OwnerScales:
    """Physical work for *one* owner under an external exclusive transaction.

    The group digest binds this owner to all other proposals from the same
    operation. It conveys no permission and does not establish quiescence.
    Keep failed objects for diagnosis; never release traffic or retry here.
    """
    def __init__(self,cache,runner,identity,epoch,*,expected,proposal,operation,
                 payload_limit,group,layers=None):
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
        group.check(identity,self.operation,self.proposal)
        require(fingerprint({k:v for k,v in proposal.items() if k!='sha256'})==self.proposal
                and fingerprint({k:v for k,v in expected.items() if k!='sha256'})==self.inventory,
                'EP_SCALE_PROPOSAL_DIGEST')
        observed=self._live(before=True)
        require(observed['sha256']==self.inventory,'EP_SCALE_PLACEMENT')
        spec,_=proposal_spec(SCALE_NAME,expected['encoding'])
        declared={r['layer']:r for r in expected['layers']}
        selected=list(declared) if layers is None else layers
        require(type(selected) in (tuple,list) and selected and all(map(natural,selected))
                and list(selected)==sorted(set(selected)) and set(selected)<=set(declared)
                and list(selected)==[r['layer'] for r in proposal['records']]
                and proposal['all_expert_layers'] is (layers is None),'EP_SCALE_SELECTION')
        require(proposal['name']==SCALE_NAME and proposal['mode']==spec.mode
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
            self.work.append(ScaleWrite(cache.pins[key],declared[r['layer']],
                                        encoding=expected['encoding'],payload_limit=payload_limit,proposal=r))
        self.phase='ready'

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
                    attempted=sum(w.attempted for w in self.work),copies=sum(w.written for w in self.work),
                    recovery_required=any(w.attempted for w in self.work),recovery_proven=False,
                    actual_consumption=None)

    def precommit(self):
        require(self.phase=='ready','EP_SCALE_OWNER_STATE')
        try:
            require(self._live(before=True)['sha256']==self.inventory,'EP_SCALE_PLACEMENT')
            for change in self.work:
                change.precommit()
            return self.status()
        except BaseException:
            self.phase='rejected'
            raise

    def install(self):
        self.precommit()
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
            return self.verify()
        except BaseException:
            self.phase='uncertain'
            raise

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
