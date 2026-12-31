"""Paired Qwen4 control, one ordinary model SUM per real TP group and step."""
from collections import Counter
from functools import partial
import threading
import torch.distributed as dist
from . import service_layer_roles as roles
from .quant_squeeze_v2 import SqueezeV2

from .environment import fingerprint
from .quant_squeeze_v2 import require
from .service_admission import deployment, location_identity
from .service_catalogue import CONTRACTS, TP_NAME
from .service_local_roles import Inventory as LocalInventory
from .service_q4_row_extent import PrefixSchedule
from .service_qsa_replicas import local_group, runner_signature
from .service_tp_site import (candidate, local_objects, ordered_projection,
                              ordinary_projection, check_replica_sites)
from .service_tp_sum import Q4Sum

NAMES = (TP_NAME,)


def _semantic():
    spec = CONTRACTS[TP_NAME]
    return dict(name=TP_NAME, version=spec.version, mode=spec.mode, gain=spec.gain)


def verify_sites(rows, owners, identities, name):
    owners.verify_identities(identities)
    require(name == TP_NAME and len(rows) == len(owners.members), 'SUM_MEMBERS')
    spec = CONTRACTS[name]
    first = rows[0]
    for i, (r, x) in enumerate(zip(rows, identities, strict=True)):
        d = r['dispatch']
        expected = location_identity(x, r['site'], r['method'], r['ownership'],
                                     dict(operands=r['operands'], role=spec.role.version, dispatch=d))
        require(tuple(local_group(x)) == owners.world and ordered_projection(x,'q4') == len(d['group'])
                and x['runtime'] == identities[0]['runtime']
                and x['software']['sha256'] == identities[0]['software']['sha256']
                and r['rank'] == owners.members[i] and r['boot'] == owners.boots[i]
                and r['site'] == first['site'] and r['binding_method'] == SumLayers.__name__
                and r['semantic'] == _semantic() and r['witness'] == expected
                and r['operands'] == first['operands']
                and r['replica']==r['operands'], 'SUM_MEMBER_IDENTITY')
    by_rank = {r['rank']:r for r in rows}
    check_replica_sites(by_rank,owners.tp,{x['rank']:x for x in identities},spec,'q4',live=True)
    return fingerprint(dict(service=owners.service, groups=owners.tp, boots=owners.boots,
                            name=name, witnesses=[r['witness'] for r in rows]))


def _pins(r, module, identity, path, *, slots=None):
    from vllm.distributed.parallel_state import get_tp_group
    tp = get_tp_group()
    comm = tp.device_communicator
    site, layer, projection, linear, reader = local_objects(r,True,path)
    ordinary_projection(layer,module,comm,True,len(tp.ranks),tp.rank_in_group,tp)
    require(module is linear and list(tp.ranks) == identity['tp']
            and tp.ranks[tp.rank_in_group] == identity['rank'] and r.batch_sharder is None
            and comm.device_group is tp.device_group and tp.use_custom_op_call, 'SUM_GROUP_DRIFT')
    if slots is not None:
        slots.extend(((id(comm),'all_reduce'),(id(projection),'forward'),
                      (id(linear),'forward'),(id(reader),'combine_and_mix')))
    return (tp.all_reduce, site, id(tp), tuple(tp.ranks), tp.rank_in_group, tp.unique_name, id(comm),
            id(tp.cpu_group), id(tp.device_group), comm.all_reduce, dist.all_reduce,
            r.execute_model, r.prepare_inputs, layer.forward, projection.forward, module.forward,
            reader.combine_and_mix, Q4Sum.operands(module), module.input_size)


class Inventory(LocalInventory):
    layered=NAMES

    def __init__(self, runner, identity):
        local_group(identity)
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.runner, self.identity = runner, identity
        self.boot = fingerprint(identity)
        self.records, self.errors, self.writers = {}, {}, {}
        try:
            require(deployment(runner) == identity['runtime'], 'SUM_DEPLOYMENT')
            record, module, trial = candidate(runner, identity, CONTRACTS[TP_NAME])
            require(trial is None and record['method'] == Q4Sum.__name__, 'SUM_DISCOVERY')
            self.layers,self.kinds=roles.text_axis(runner,'q4')
            self.review=record['dispatch']['geometry']
            evidence=record.pop('upstream')
            self.runner_evidence.setdefault('measured',{}).update(evidence['measured'])
            self.runner_evidence.setdefault('unverified',[]).extend(evidence['unverified'])
            record.update(binding_method=SumLayers.__name__,rank=identity['rank'],boot=identity['boot'],
                          semantic=_semantic())
            slots=[(id(runner),'execute_model'),(id(runner),'prepare_inputs')]
            pins=tuple(_pins(runner,m,identity,p,slots=slots)
                       for m,p in zip(module,record['dispatch']['paths'],strict=True))
            self.writers[TP_NAME]=tuple(dict.fromkeys(slots))
            self.group_call = pins[0][0]
            self.records[TP_NAME] = (record, module, SumLayers, pins)
        except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
            self.errors[TP_NAME] = str(exc)[:150] or type(exc).__name__

    def target(self, name):
        require(name in self.records, self.errors.get(name,'SUM_SITE'))
        rec, module, adapter, pins = self.records[name]
        require(fingerprint(self.identity) == self.boot and deployment(self.runner) == self.identity['runtime']
                and self.owns(name,module) and pins==tuple(_pins(self.runner,m,self.identity,p)
                    for m,p in zip(module,rec['dispatch']['paths'],strict=True)), 'SUM_DRIFT')
        return rec, module, adapter


class ReplicaSum(Q4Sum):
    """One projection within a service lease. Never installs its own monitor."""
    def __init__(self,runner,module,inventory,spec,site,watch):
        self.inventory=inventory
        super().__init__(runner,module,inventory,spec,site=site,watch=watch)

    def same_binding(self):
        if not super().same_binding():
            return False
        t = self.tp
        ordinary_projection(self.layer,self.module,self.comm,True,t.world_size,t.rank_in_group,t)
        return (t.use_custom_op_call and list(t.ranks) == self.inventory.identity['tp']
                and t.all_reduce == self.inventory.group_call
                and self.runner.batch_sharder is None)

    def row_mapping(self,rows):
        axis = self.axis
        require(axis is not None and axis['extent']['physical'] == rows, 'SUM_PHYSICAL_ROWS')
        return self.request, len(axis['requests']), dict(valid_rows=axis['extent']['valid'])

    def committed_reader(self,row):
        s = row['source_sample']
        self.padding += s['padding']
        self.axis['receipt'] = dict(step=row['step'],source=row['source'],result=row['received']['sha256'])
        return s['valid_changed']

class SumLayers(PrefixSchedule,SqueezeV2):
    """One schedule and one synchronous monitor, with a separate ballot per physical SUM."""
    name=TP_NAME
    inventory_type=Inventory

    @staticmethod
    def operands(modules):
        items=[dict(Q4Sum.operands(m),global_input_width=m.input_size) for m in modules]
        return items[0] if len(items)==1 else dict(by_site=items)

    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,self.name,measure)
        self._init_schedule(runner,module,inventory,spec,measure)
        self.paths=tuple(inventory.records[self.name][0]['dispatch']['paths'])
        self.points=[]
        self.watch=self.current=self.operation=None
        self.cursor=0
        for obj,path in zip(module,self.paths,strict=True):
            point=ReplicaSum(runner,obj,inventory,spec,path,self.watch)
            self.points.append(point)
            self.watch=point.watch
        self.comm=self.points[0].comm
        require(all(p.comm is self.comm and p.tp is self.points[0].tp for p in self.points),
                'SUM_SHARED_TRANSPORT')

    def bound(self):
        return self.inventory.owns(self.name,self.module) and all(p.bound() for p in self.points)

    def active(self):
        return self.current is not None and self.current.active()

    def attach(self):
        require(not self.pins and not self.steps and self.operation and
                all(p.same_binding() for p in self.points),'SUM_ATTACH')
        try:
            self.points[0].start_transport(self)
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            self._bind(self.comm,'all_reduce',self._collective)
            for i,p in enumerate(self.points):
                p.wire=self.points[0].wire
                p.operation=fingerprint([self.operation,i,p.site_path,p.ident[0]])
                self._bind(p.projector,'forward',partial(self._projection,i))
                self._bind(p.module,'forward',p.line)
                self._bind(p.reader,'combine_and_mix',partial(self._read,p))
        except BaseException:
            self.detach()
            raise

    def detach(self):
        require(self.watch.active is None and not any(p.projecting or p.linear for p in self.points),'TP_LIVE')
        super().detach()
        self.watch.stop()
        for point in self.points:
            point.wire=None

    def prepare(self,base,*args,**kwargs):
        # Preserve the runner call exactly once. A bad local schedule must
        # still enter the peer vote with a refusal at each target.
        completed=[]
        def once(*a,**kw):
            batch=base(*a,**kw)
            completed.append(batch)
            return batch
        try:
            batch=super().prepare(once,*args,**kwargs)
        except Exception as exc:
            if not completed:
                raise
            self.first_failure=self.first_failure or str(exc)[:160]
            batch=completed[0]
        if self.thread==threading.get_ident():
            self.cursor=0
            for p in self.points:
                p.seen=p.failed_step=False
                p.thread,p.frame,p.steps=self.thread,self.frame,self.steps
                p.axis=dict(self.axis) if self.axis else None
                p.request=fingerprint(dict(self.axis or {},site=p.site_path))
        return batch

    def _projection(self,i,base,*args,**kw):
        if self.thread!=threading.get_ident():
            return base(*args,**kw)
        p=self.points[i]
        if i!=self.cursor or self.current is not None:
            self.first_failure=self.first_failure or 'SUM_LAYER_ORDER'
        self.current=p
        p.first_failure=p.first_failure or self.first_failure
        return p.projection(base,*args,**kw)

    def _collective(self,base,input_,*args,**kw):
        point=self.current
        if point is None:
            return base(input_,*args,**kw)
        return point.collective(base,input_,*args,**kw)

    def _read(self,p,base,*args,**kw):
        if self.thread!=threading.get_ident():
            return base(*args,**kw)
        out=p.read(base,*args,**kw)
        if p is not self.current or not p.seen or p.pending is not None or not p.axis or 'receipt' not in p.axis:
            p.reject('TP_MISSING_READER')
        self.first_failure=self.first_failure or p.first_failure
        self.current=None
        self.cursor+=1
        return out

    def execute(self,base,scheduler_output,*args,**kwargs):
        def run(*a,**kw):
            self.cursor=0
            try:
                out=base(*a,**kw)
                if self.thread is None:
                    return out
                self.stats.counts.clear()
                for p in self.points:
                    self.stats.counts.update(p.stats.counts)
                    self.first_failure=self.first_failure or p.first_failure
                if self.cursor==len(self.points) and all(p.axis and 'receipt' in p.axis for p in self.points):
                    receipts=[p.axis['receipt'] for p in self.points]
                    self.axis['receipt']=(receipts[0] if len(receipts)==1 else
                            [dict(r,point=i,physical=self.axis['extent']['physical'])
                             for i,r in enumerate(receipts)])
                else:
                    self.first_failure=self.first_failure or 'SUM_INCOMPLETE'
                return out
            finally:
                self.current=None
                for p in self.points:
                    p.thread=p.pending=p.frame=p.axis=None
        return super().execute(run,scheduler_output,*args,**kwargs)

    def report(self):
        result=super().report()
        layers=[dict(p.report(),site=p.site_path,detail_omitted=p.completed-len(p.receipts))
                for p in self.points]
        if len(layers)==1:
            result.update(layers[0],pins=result['pins'],idle=result['idle'],
                          first_failure=result['first_failure'] or layers[0]['first_failure'],
                          missing=result['missing'],rejected=result['rejected'])
            return result
        # Monitor ownership is shared. Report it once so the per-layer evidence
        # remains stable between the last read and removal of the hooks.
        for layer in layers:
            for key in ('monitor_active','pins','idle'):
                layer.pop(key)
        result.update(points=layers,native_proven=False,monitor_active=self.watch.slot is not None,
                      membership_sha256=fingerprint([layer['membership_sha256'] for layer in layers]),
                      batches=dict(sum((p.batches for p in self.points),Counter())),
                      reader=self.spec.role.reader('q4'),role=self.spec.role.key)
        for field in ('readers','sums','refusals','unchanged_sources','changed_elements','padding'):
            result[field]=sum(p[field] for p in layers)
        return result
