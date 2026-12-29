"""Bind per-step INT8 producer events to installed projection sites.

The engine owner supplies the lifetime and validated token spans. This
adapter does not open a service or authorize a transition. Selection is
closed over the physical projection and any shared production event.
"""
from collections import Counter
from dataclasses import dataclass, replace
from types import MappingProxyType
from .service_projection_events import Edge, ProductionStep, require
from .service_projection_plan import UNITS, PRODUCER_ADAPTER
from .service_projection_readers import ReaderStep, PredecessorStep
from .service_projection_snapshots import PersistentStep
from .service_catalogue import CONTRACTS, PROJECTION
from .environment import fingerprint


# Both the ticket and execution use the semantic unit in the installed plan.
# Grouped experts have a separate physical adapter, even for the same name.
_ADAPTERS = MappingProxyType({
    unit:(step,version)
    for step,version in ((ProductionStep,PRODUCER_ADAPTER),
                         (ReaderStep,'linear_reader.1'),
                         (PredecessorStep,'shared_predecessor.1'),
                         (PersistentStep,'linear_snapshot.1'))
    for unit in step.units
})


def adapter(spec):
    route=_ADAPTERS.get(UNITS.get(spec.mode))
    require(spec.role==PROJECTION and route is not None and
            spec.persistent==(route[0] is PersistentStep),'ROLE')
    return route


@dataclass(frozen=True)
class LinearSet:
    manifest: str
    selection: str
    binding: str
    name: str
    # A physical path can own multiple logical slices of a fused projection.
    physical: tuple
    separate: tuple
    version: str
    epoch: str

    def for_producer(self,name):
        # Only for an identical, already closed producer scope in this binding.
        spec=CONTRACTS[name]
        require(adapter(CONTRACTS[self.name])[0] is adapter(spec)[0] is ProductionStep,'ROLE')
        return replace(self,name=name,version=spec.version)

    @property
    def ticket(self):
        return fingerprint(dict(manifest=self.manifest,selection=self.selection,binding=self.binding,
                                name=self.name,version=self.version,epoch=self.epoch,
                                adapter=adapter(CONTRACTS[self.name])[1],
                                physical=self.physical,separate=self.separate))


def independent_readers(paths):
    """Each ordinary linear owns its packet. None is not a second reader."""
    require(paths and len(set(paths))==len(paths) and all(type(p) is str and p for p in paths),
            'LINEAR_READER_SET')
    return tuple((p,None) for p in paths)


def selection(cache,runner,identity,epoch,name,*,layers=None,module_glob=None,shared_inputs=False):
    spec=CONTRACTS[name]
    step,_=adapter(spec)
    view=cache.view(runner,identity,epoch,layers=layers,module_glob=module_glob)
    from .bindings.adapters import adapter_for
    selected=adapter_for(cache.profile)
    independent=bool(selected and selected.cache=='independent')
    groups={}
    pairs={}
    require(view['referenced']==view['selected']>0,'INCOMPLETE')
    for item in view['records']:
        role,layer=item['role'],item['layer']
        require(role!='experts','GROUPED_ADAPTER_REQUIRED')
        key=(role,layer)
        pin=cache.pins[key]
        require(pin.path==item['path'] and pin.role==role and pin.layer==layer,'PIN')
        groups.setdefault(pin.path,[]).append((role,layer,pin.split))
        if not independent and role in ('qkv','qsa_index'):
            pairs.setdefault(layer,{})[role]=pin.path
    separate=[]
    for layer,roles in sorted(pairs.items()):
        # A runtime branch may reuse a single dynamic packet. A request for
        # one consumer cannot change its producer without proving exclusivity.
        require(set(roles)=={'qkv','qsa_index'},'SHARED_CLOSURE')
        if roles['qkv']!=roles['qsa_index']:
            separate.append((roles['qkv'],roles['qsa_index']))
    for path,owners in groups.items():
        if len(owners)>1:
            require(len(owners)==2 and {role for role,_,_ in owners}=={'qkv','qsa_index'}
                    and len({layer for _,layer,_ in owners})==1
                    and owners[0][2] and owners[0][2]==owners[1][2],'ALIAS')
        else:
            require(owners[0][2] is None,'PARTIAL_FUSION')
    physical=tuple(sorted((p,tuple(sorted(v))) for p,v in groups.items()))
    if step is not ProductionStep:
        require(selected, 'READER_DOMAIN')
        qsa=selected.cache=='separate' and len(separate)*2==len(physical)
        queries=selected.cache=='joint' and all(len(group)==1 and group[0][0] in ('query','index_query')
                                              for _,group in physical)
        shared=(spec.persistent or shared_inputs) and selected.cache=='joint' and all(
            len(group)==1 and group[0][0] in ('shared_gate_up','shared_down') for _,group in physical)
        if shared:
            up={i for _,g in physical for r,i,_ in g if r=='shared_gate_up'}
            down={i for _,g in physical for r,i,_ in g if r=='shared_down'}
            require(up and up==down,'SHARED_PAIR_REQUIRED')
        if independent:
            require(all(len(g)==1 for _,g in physical),'SINGLE_READER_ALIAS')
            separate=independent_readers(tuple(p for p,_ in physical))
        require(independent or qsa or queries or shared,'READER_DOMAIN')
        if step is PredecessorStep:
            require((independent or qsa) and separate,'PREDECESSOR_SEPARATE_PAIR')
    return LinearSet(view['manifest'],view['selection'],view['binding'],name,
                     physical,tuple(separate),spec.version,epoch)


def _resolve(cache,scope):
    require(not cache.revoked and cache.epoch==scope.epoch and cache.digest==scope.manifest,
            'GENERATION')
    targets={}
    for path,owners in scope.physical:
        for role,layer,split in owners:
            first=cache.pins[(role,layer)]
            obj=first.methods[0]
            require(first.path==path and first.split==split and
                    targets.setdefault(path,obj) is obj, 'OWNER')
    return targets


class BoundDispatch:
    """Single rank, one verified binding. The caller owns the scheduler fence."""

    def __init__(self,cache,runner,identity,epoch,name,ticket,*,layers=None,module_glob=None,
                 measure=False, target=None, current_stream=None):
        from .service_worker import RECIPES
        if target is None:
            scope=selection(cache,runner,identity,epoch,name,layers=layers,module_glob=module_glob)
        else:
            inv=target.inventory
            require(inv.runner is runner and inv.identity is identity and inv.cache is cache and
                    inv.targets[name] is target and target.scope.name==name and inv.epoch==epoch and
                    layers is None and module_glob is None, 'STALE_TARGET')
            scope=target.scope
            inv.current(scope)
        self.lease=None
        self.current_stream=current_stream
        self.uncertain=False
        require(type(ticket) is str and ticket==scope.ticket, 'SCOPE_DRIFT')
        self.scope=scope
        self.cache=cache
        self.runner=runner
        self.identity=identity
        self.epoch=epoch
        self.spec=RECIPES[name]
        self.step_type=adapter(CONTRACTS[name])[0]
        self.modules=_resolve(cache,scope)
        self.paths={id(m):k for k,m in self.modules.items()}
        require(len(self.paths)==len(self.modules),'DUPLICATE_MODULE')
        self.shared=dict(scope.separate)
        self.history=None
        if self.step_type is PredecessorStep:
            from .service_scale_history import History
            require(self.shared and len(self.modules)==sum(1+(p is not None) for p in self.shared.values()) and callable(current_stream)
                    and len(identity['tp'])>=1,'PREDECESSOR_SITE')
            self.history=History(scope.separate,identity['runtime']['capacity'])
        self.events=Counter()
        self.routes=Counter()
        self.reads=Counter()
        self.changed=Counter()
        self.valid=Counter()
        self.rows=Counter()
        self.multiple=Counter()
        self.bands=Counter()
        # The producer length is not necessarily the actual QMM row count
        # (the indexer may read only a prefix). Keep both in fixed buckets.
        self.step_routes={}
        self.by_reader={path:{} for path in self.modules}
        self.members=Counter()
        self.changed_multi=Counter()
        self.measure=measure
        self.observer=None
        self.step=None
        self.failure=None

    def _live(self):
        require(not self.failure and not self.cache.revoked and
                self.cache.epoch==self.scope.epoch,'GENERATION')

    def check_targets(self, pins=()):
        # Validate object identity without a second candidate search or a
        # weight transfer. Bound methods changed by this adapter must be
        # checked against its own pins by the caller.
        from .service_projection_binding import method_stamp, path_for, layout, tensors
        self.cache.check_generation(self.runner,self.identity,self.epoch)
        originals={(id(obj),key):(wrapper,base) for obj,key,wrapper,base,_ in pins}
        for path,owners in self.scope.physical:
            module=self.modules[path]
            for role,layer,split in owners:
                item=self.cache.pins[(role,layer)]
                require(path_for(self.cache.model,self.cache.prefix,layer,role,
                                 parents=item.parents)==(path,split),
                        'STALE_FUSION')
                require(self.runner.model.get_submodule(path) is module, 'STALE_MODULE')
                live=list(method_stamp(module))
                owned=originals.get((id(live[4]),'apply'))
                if owned:
                    hook,base=owned
                    require(live[5] is hook, 'STALE_HOOK')
                    live[5]=getattr(base,'__func__',base)
                require(all(a is b for a,b in zip(live,item.methods,strict=True)), 'STALE_METHOD')
                now=list(tensors(module,False))
                require(len(now)==len(item.pointers) and
                        all(a==b and t is u and layout(u)==desc
                            for (a,t,desc),(b,u) in zip(item.pointers,now,strict=True)),'STALE_STORAGE')

    def begin(self, pins=()):
        self._live()
        require(self.step is None,'ACTIVE')
        self.check_targets(pins)
        if self.step_type is PersistentStep:
            self.step=PersistentStep(self.spec,self.modules,self.lease)
        elif self.step_type is PredecessorStep:
            self.step=PredecessorStep(self.spec,self.modules,measure=self.measure,
                                     current_stream=self.current_stream,history=self.history)
        elif self.step_type is ReaderStep:
            require(callable(self.current_stream),'READ_STREAM')
            self.step=ReaderStep(self.spec,self.modules,measure=self.measure,current_stream=self.current_stream)
        else:
            # Only a complete, separate main/index closure has the checked
            # common prefix. Other adapters retain their own span semantics.
            compact = self.spec.mode=='saturation' and len(self.modules)==2*len(self.shared)
            self.step=self.step_type(self.spec,self.modules,measure=self.measure,
                                     contiguous_saturation=compact)

    def produce(self,module,source,pair,spans,stream,*,prepared=False,prefix=None):
        """prepared means that the *actual* prepared-input path was taken."""
        self._live()
        require(self.step is not None,'NO_STEP')
        path=self.paths.get(id(module))
        require(path is not None and self.modules[path] is module,'PRODUCER')
        edges=[Edge(path,module,len(source))]
        if prepared:
            require(self.shared.get(path) is not None and prefix is not None,'SHARED_ROUTE')
            other=self.shared[path]
            edges.append(Edge(other,self.modules[other],prefix))
        else:
            require(prefix is None,'UNEXPECTED_PREFIX')
        spans=tuple(spans)
        result=self.step.produce(source,pair,spans,edges,stream)
        if self.observer is not None:
            self.observer.observe(source,pair,spans,edges,result,self.events['steps']+1)
        route='shared' if prepared else 'local'
        size=len(source)
        band=str(size) if size in (1,255,256,257) else ('2-254' if size<255 else '258+')
        self.members[len(spans)]+=1
        self.routes[route]+=1
        self.bands[route+'/'+band]+=1
        for edge in edges:
            self.step_routes[edge.path]=route+'/'+band
        return result

    def consume(self,module,stream,op,*args,**kwargs):
        self._live()
        require(self.step is not None,'NO_STEP')
        path=self.paths.get(id(module))
        require(path is not None and self.modules[path] is module,'CONSUMER')
        return self.step.consume(path,stream,op,*args,**kwargs)

    def end(self):
        """An untouched reader is not an error if its producer never ran."""
        self._live()
        require(self.step is not None,'NO_STEP')
        try:
            outcome=self.step.finish()
        except Exception as error:
            self.abort(error)
            raise
        for path,item in self.step.readbacks.items():
            name=self.step_routes.pop(path)
            bucket=self.by_reader[path].setdefault(name,Counter())
            bucket.update(calls=1,rows=item['physical'],valid=item['valid'],changed=item['changed'],
                          multi=int(item['members']>1),
                          multi_changed=item['changed'] if item['members']>1 else 0)
            self.changed[path]+=item['changed']
            self.valid[path]+=item['valid']
            self.rows[path]+=item['physical']
            if item['members']>1:
                self.multiple[path]+=1
                self.changed_multi[path]+=item['changed']
        require(not self.step_routes,'UNJOINED_ROUTE')
        if self.observer is not None:
            self.observer.close(self.step.readbacks)
        self.step=None
        self.events.update(outcome['events'])
        self.events['steps']+=1
        self.reads.update(outcome['consumed'])
        return outcome

    def abort(self,error):
        if self.history is not None:
            self.history.clear()
        if self.failure is None:
            self.failure=(self.step.first_error if self.step else None) or str(error)[:160]
            self.events['failed']+=1
        if self.step is not None:
            self.uncertain |= bool(getattr(self.step,'uncertain',False))
            self.step_routes.clear()
            self.step.pending.clear()
            self.step=None

    def report(self):
        extra={} if self.lease is None else dict(snapshot=self.lease.evidence())
        if self.history is not None:
            extra['scale_history']=self.history.report()
        if self.observer is not None:
            extra['numeric_sample']=self.observer.report()
        return dict(**extra,ticket=self.scope.ticket,events=dict(self.events),routes=dict(self.routes),
                    changed_rows=dict(self.changed),valid_rows=dict(self.valid),physical_rows=dict(self.rows),
                    multi_reads=dict(self.multiple),route_sizes=dict(self.bands),
                    reader_routes={p:{k:dict(v) for k,v in groups.items()}
                                   for p,groups in self.by_reader.items()},
                    multi_changed_rows=dict(self.changed_multi),producer_members=dict(self.members),
                    physical_reads=dict(self.reads),unobserved=sorted(set(self.modules)-self.reads.keys()),
                    first_failure=self.failure,open_step=self.step is not None)
