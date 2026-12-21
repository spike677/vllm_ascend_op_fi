"""Paired Qwen4 control, one ordinary model SUM per real TP group and step."""
import torch.distributed as dist

from .environment import fingerprint
from .quant_squeeze_v2 import require
from .service_admission import deployment, location_identity
from .service_catalogue import CONTRACTS, TP_NAME
from .service_local_roles import Inventory as LocalInventory
from .service_q4_row_extent import PrefixSchedule
from .service_qsa_replicas import local_group, runner_signature
from .service_tp_site import (candidate, local_objects, ordered_projection,
                              ordinary_projection, validate_group)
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
                and r['site'] == first['site'] and r['binding_method'] == ReplicaSum.__name__
                and r['semantic'] == _semantic() and r['witness'] == expected
                and r['operands'] == first['operands']
                and r['replica'] == {k:v for k,v in r['operands'].items() if k != 'global_input_width'}
                and dict(d,group=[],group_name='') == dict(first['dispatch'],group=[],group_name=''),
                'SUM_MEMBER_IDENTITY')
    by_rank = {r['rank']:r for r in rows}
    for team in owners.tp:
        validate_group([by_rank[r] for r in team],team,spec,discovery_model='q4')
    return fingerprint(dict(service=owners.service, groups=owners.tp, boots=owners.boots,
                            name=name, witnesses=[r['witness'] for r in rows]))


def _pins(r, module, identity):
    from vllm.distributed.parallel_state import get_tp_group
    tp = get_tp_group()
    comm = tp.device_communicator
    site, layer, projection, linear, reader = local_objects(r,True)
    ordinary_projection(layer,module,comm,True,len(tp.ranks),tp.rank_in_group)
    require(module is linear and list(tp.ranks) == identity['tp']
            and tp.ranks[tp.rank_in_group] == identity['rank'] and r.batch_sharder is None
            and comm.device_group is tp.device_group and tp.use_custom_op_call, 'SUM_GROUP_DRIFT')
    return (tp.all_reduce, site, id(tp), tuple(tp.ranks), tp.rank_in_group, tp.unique_name, id(comm),
            id(tp.cpu_group), id(tp.device_group), comm.all_reduce, dist.all_reduce,
            r.execute_model, r.prepare_inputs, layer.forward, projection.forward, module.forward,
            reader.combine_and_mix, Q4Sum.operands(module), module.input_size)


class Inventory(LocalInventory):
    def __init__(self, runner, identity):
        local_group(identity)
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.runner, self.identity = runner, identity
        self.boot = fingerprint(identity)
        self.records, self.errors = {}, {}
        try:
            require(deployment(runner) == identity['runtime'], 'SUM_DEPLOYMENT')
            record, module, trial = candidate(runner, identity, CONTRACTS[TP_NAME])
            require(trial is None and record['method'] == Q4Sum.__name__, 'SUM_DISCOVERY')
            record.update(binding_method=ReplicaSum.__name__,rank=identity['rank'],boot=identity['boot'],
                          replica=Q4Sum.operands(module),semantic=_semantic())
            pins = _pins(runner,module,identity)
            self.group_call = pins[0]
            self.records[TP_NAME] = (record, module, ReplicaSum, pins)
        except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
            self.errors[TP_NAME] = str(exc)[:150] or type(exc).__name__

    def target(self, name):
        require(name in self.records, self.errors.get(name,'SUM_SITE'))
        rec, module, adapter, pins = self.records[name]
        require(fingerprint(self.identity) == self.boot and deployment(self.runner) == self.identity['runtime']
                and pins == _pins(self.runner,module,self.identity), 'SUM_DRIFT')
        return rec, module, adapter


class ReplicaSum(PrefixSchedule,Q4Sum):
    inventory_type = Inventory

    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,TP_NAME,measure)
        super().__init__(runner,module,inventory,spec)

    def prepare(self,base,*args,**kwargs):
        # A local observation failure must still reach the peer ballot.
        # Never retry or suppress a failure inside the real runner.
        completed = []
        def once(*a,**kw):
            batch = base(*a,**kw)
            completed.append(batch)
            return batch
        try:
            return super().prepare(once,*args,**kwargs)
        except Exception as exc:
            if not completed:
                raise
            self.reject(exc)
            return completed[0]

    def same_binding(self):
        if not super().same_binding():
            return False
        t = self.tp
        ordinary_projection(self.layer,self.module,self.comm,True,t.world_size,t.rank_in_group)
        return (t.use_custom_op_call and list(t.ranks) == self.inventory.identity['tp']
                and t.all_reduce == self.inventory.group_call
                and self.runner.batch_sharder is None)

    def row_mapping(self,rows):
        axis = self.axis
        require(axis is not None and axis['extent']['physical'] == rows, 'SUM_PHYSICAL_ROWS')
        return fingerprint(axis), len(axis['requests']), dict(valid_rows=axis['extent']['valid'])

    def committed_reader(self,row):
        s = row['source_sample']
        self.padding += s['padding']
        self.axis['receipt'] = dict(step=row['step'],source=row['source'],result=row['received']['sha256'])
        return s['valid_changed']
