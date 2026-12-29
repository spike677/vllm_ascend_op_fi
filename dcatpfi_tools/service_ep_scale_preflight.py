"""Explicit, read-only EP scale rehearsal for an isolated, single-API validation job.

Run at the cold and final observation points only. This Worker has neither a
transition method nor a grant. Ordinary discovery never reads the scale bytes.
"""
import os
from pathlib import Path

from .service_discovery import ReadOnlyWorker, check, final_request
from .service_replicas import launch, natural

MODE = 'q4-ep-scale-preflight'
NAME = 'b3.row21.weight_scale_corruption'


def operation(run, phase, port=None):
    from .service_replicas import capture_id
    if port is None:
        from .service_dedicated_worker import _archive
        port = getattr(_archive.get(), 'discovery_port', None)
    check(type(port) is int and 0 < port < 65536, 'EP_DISCOVERY_PORT')
    return capture_id(dict(run=run, profile='q4', port=port, api_count=1), phase)


def preflight_payload(worker, stage, data):
    if stage != 'resolve':
        return data
    payload = dict(data)
    port = payload.pop('discovery_port', None)
    operation(launch(), 'startup', port)
    check(getattr(worker, '_dcat_discovery_port', port) == port, 'EP_DISCOVERY_PORT')
    worker._dcat_discovery_port = port
    return payload


def sample(worker, row, phase):
    import torch
    from fault_injection.b3.service_expert_domain import inspect_owner
    identity = worker._dcat_service_identity
    group = identity['replica']
    run = launch()
    check(identity['profile']=='q4' and group['run']==row['run']==run
          and group['rank']==row['rank']==identity['rank'] and row['boot']==identity['boot']
          and len(group['ep'])==len(group['dp'])==2 and len(group['tp'])==1
          and identity['eager'] and identity['measure'] is identity['plugin'] is False
          and getattr(worker.model_runner, 'execute_model_state', None) is None, 'EP_SCALE_WORKER')
    cache, error = worker._dcat_projection_cache
    check(cache is not None and not error and cache.expert_formats=={'W4A8_DYNAMIC'},
          'EP_SCALE_INVENTORY')
    facts = row['projection_inventory']['expert_slots']
    check(facts.get('layers') and all(x.get('operands') for x in facts['layers']), 'EP_FIELDS')
    with torch.inference_mode():
        torch.npu.synchronize()
        report = inspect_owner(cache, worker.model_runner, identity, identity['boot'],
                               expected=facts, name=NAME,
                               operation=operation(run,phase,getattr(worker,'_dcat_discovery_port',None)),
                               payload_limit=65536)
        torch.npu.synchronize()
    return report


class ScaleWorker:
    def dcat_service(self, stage, data):
        check(os.environ.get('DCAT_DISCOVERY_EP')==MODE and
              os.environ.get('DCAT_DISCOVERY_FINAL')=='before_stop' and
              os.environ.get('DCAT_DISCOVERY_SCOPE')=='catalogue' and
              os.environ.get('DCAT_DISCOVERY_DIR')=='/evidence', 'EP_SCALE_ENV')
        row = ReadOnlyWorker.dcat_service(self, stage, preflight_payload(self,stage,data))
        if stage!='resolve':
            return row
        folder = Path('/evidence')/(launch()+'-api-0')
        previous = getattr(self,'_dcat_ep_scale_phase',None)
        start = folder/'discovery-startup.json'
        if previous is None:
            check(not start.exists(),'EP_LATE_START')
            phase = 'startup'
        else:
            check(previous=='startup' and start.is_file(), 'EP_REPEATED_SAMPLE')
            marker = final_request(folder)
            check(marker.is_file() and not marker.is_symlink() and marker.stat().st_size==0,
                  'EP_FINAL_MARKER')
            phase = 'before_stop'
        self._dcat_ep_scale_phase = 'incomplete'
        try:
            row['expert_scales'] = sample(self,row,phase)
        except (ValueError, KeyError, AttributeError, IndexError, TypeError) as exc:
            # Preserve the inventory and the failed phase for offline diagnosis.
            row['expert_scales'] = dict(reason=type(exc).__name__+' '+str(exc)[:160],
                                        write_authorized=False)
        self._dcat_ep_scale_phase = phase
        return row


def reconcile(census, view, *, startup=None):
    """Use the installed placement join. Check every field again after the workload."""
    from .service_replica_target import expert_proposals
    phase = 'startup' if startup is None else 'before_stop'
    run = census['run']
    check(census['apis']==[0] and natural(census['api_count']) and census['api_count']==1
          and census['profile']=='q4' and census['width']==1 and census['development_only']
          and census['phase']==view['phase']==phase and view['operation']==operation(run,phase,census['port'])
          and not census['control_enabled'], 'EP_SCALE_SCOPE')
    from .service_replicas import merge_views
    # The owner roster belongs to startup. Prove that both observations use it.
    if startup is not None:
        check(merge_views([view],startup=[startup])==census,'EP_SCALE_CENSUS')
        roster = merge_views([startup])
    else:
        check(merge_views([view])==census,'EP_SCALE_CENSUS')
        roster = census
    reports = [r['expert_scales'] for r in view['sites']]
    proof = expert_proposals(roster,view['identity'],view['sites'],reports,
                             operation=view['operation'],name=NAME)
    if startup is not None:
        check(startup['phase']=='startup' and startup['operation']==operation(run,'startup',census['port'])
              and startup['identity']==view['identity'], 'EP_SCALE_START')
        before = [r['expert_scales'] for r in startup['sites']]
        expert_proposals(roster,view['identity'],startup['sites'],before,
                         operation=startup['operation'],name=NAME)
        def stable(r):
            return {k:v for k,v in r.items() if k not in ('operation','sha256')}
        check([stable(r) for r in before]==[stable(r) for r in reports],'EP_SCALE_DRIFT')
    return dict(proof, matched_after_workload=startup is not None, actual_writes=0)
