"""Deployment-specific links for installed Qwen4 dedicated tasks.

Extend the immutable build index with the paired entry and reader methods.
These are reviewed candidate routes. They are not runtime observations.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
from zipfile import ZipFile

from .dedicated_review import require
from .implementation_map import Index, selection_sources
from .paired_commands import actions


def minimum(groups):
    """Exact cover lower bound for the reviewed mutually exclusive task settings."""
    keys=sorted(groups)
    universe=set().union(*groups.values())
    require(bool(universe) and all(groups.values()),'EMPTY_COVER')
    necessary={k for k in keys if not groups[k].issubset(set().union(
        *(groups[t] for t in keys if t!=k)))}
    choices=sorted(set(keys)-necessary)
    for n in range(len(choices)+1):
        for extra in combinations(choices,n):
            picked=sorted(necessary.union(extra))
            if set().union(*(groups[t] for t in picked))==universe:
                return dict(items=len(universe),minimum_profiles=len(picked),example=picked)
    raise ValueError('NO_COVER')


def starts(docs):
    seen={}
    targets=defaultdict(set)
    tasks={}
    for doc in docs:
        task=doc['task']
        require(task not in tasks and all(row['task']==task for row in doc['commands']),
                'DUPLICATE_OR_MIXED_TASK')
        tasks[task]=doc['commands']
        for row in doc['commands']:
            key=row['alias'].lower()
            public=row['public']
            require(seen.setdefault(key,public)==public and task not in targets[public],
                    'DUPLICATE_PAIRED_NAME')
            targets[public].add(task)
    return dict(rows=minimum({t:{i for item in rows for i in item['rows']} for t,rows in tasks.items()}),
                public=minimum({t:{item['public'] for item in rows} for t,rows in tasks.items()}),
                combinations=minimum({t:{(t,item['public']) for item in rows} for t,rows in tasks.items()}),
                repeated={name:sorted(group) for name,group in targets.items() if len(group)>1},
                restart_profiles=sorted(t for t,rows in tasks.items() if any(
                    row['recovery']=='RESTART_REQUIRED' for row in rows)),
                actual_starts=None,restarts_observed=None)


# Scope-specific source links only. Do not add runtime gates in this file.
_COMMON=('~dedicated:validate ~dedicated:PairedControl.command ~dedicated:PairedControl.resolve '
         '~dedicated:PairedControl.switch ~dedicated:PairedControl._transition '
         '~dedicated_worker:scope ~dedicated_worker:DedicatedWorker.dcat_service '
         '~dedicated_worker:DedicatedWorker.dcat_visual_step snapshot_ownership:Owners.bind '
         '~paired_commands:_selection ~paired_commands:_record')
_REFS={
    'visual':('visual_site:candidate visual_site:validate_group visual:Visual.project '
              'visual:Visual.read visual:Visual.encode'),
    'q4-dp-text':('text_replica:Inventory.current text_replica:verify_sites text_replica:ReplicaText.execute '
                  'text_replica:ReplicaText.prepare text_replica:ReplicaText.observe_branch '
                  'text_replica:_Operand.record_read'),
    'q4-dp-cache':('cache_replica:Inventory.current cache_replica:verify_sites '
                   'cache_replica:_Frame.prepare'),
    'q4-dp-roles':('local_roles:Inventory.target local_roles:verify_sites'),
    'q4-dp-head':('head_replica:Inventory.target head_replica:verify_sites head_replica:_Delivery.attach '
                  'head_replica:_Delivery.normal head_replica:_Delivery.receive '
                  'head_replica:_Delivery.collect head_replica:_Delivery.sample'),
    'q4-dp-attention':('attention_replica:Inventory.target attention_replica:verify_sites '
                       'q4_row_extent:row_extent q4_row_extent:PrefixSchedule.prepare'),
    'q4-dp-sum':('tp_replica:Inventory.target tp_replica:verify_sites tp_site:expected_sources '
                 'tp_site:ordinary_projection tp_site:candidate tp_site:validate_group '
                 'q4_row_extent:row_extent q4_row_extent:PrefixSchedule.prepare '
                 'tp_replica:ReplicaSum.row_mapping tp_operand:_domain tp_operand:prepare '
                 'tp_operand:decide tp_sum:TPSum.collective tp_sum:TPSum.read '
                 'tp_replica:ReplicaSum.committed_reader'),
    'q4-ep-stack':('expert_binding:Inventory.resolve expert_binding:verify_group '
                   '~ep_stack_call:ColumnLayerSession.bind_layers ~ep_stack_call:ColumnLayerSession.gather '
                   '~ep_stack_call:ColumnLayerSession.projected ~ep_stack_call:ColumnLayerSession.finish'),
    'q4-ep-routes':('expert_binding:Inventory.resolve expert_binding:verify_group '
                    '~ep_route_call:RouteSession.gather ~ep_route_call:RouteSession.selector '
                    '~ep_route_call:GatherEdges.after_return ~ep_route_call:GatherEdges.reduce_tp '
                    '~ep_route_call:RouteSession.finish'),
}
_QSA=('qsa_replicas:Inventory.resolve qsa_replicas:verify_sites qsa_replicas:Dispatch.produce '
      'qsa_replicas:ProducerBinding.step qsa_replicas:local_group')
_RESIDENT=('~ep_resident:review_sites ~ep_resident:Resident.enable ~ep_resident:Resident.observe '
           '~ep_resident:Resident.stop ~ep_resident:Resident.status')
for _task in ('q4-dp-queries','q4-dp-scales','q4-dp-persistent'):
    _REFS[_task]=_QSA
for _task in ('q4-ep-resident-codes','q4-ep-resident-scales'):
    _REFS[_task]=_RESIDENT


def _index_key(row):
    """Old evidence is keyed by site. Only a proven Q4 counter can join it."""
    from dcatpfi_tools.b3_public_names import sampling_public,SAMPLING_COMPAT
    from fault_injection.b3.service_catalogue import SAMPLING_NAME,variant,SAMPLING_COUNTER
    if row['public']==sampling_public('q4'):
        op=row['operation']
        require(row['task']=='q4-dp-roles' and row['internal']==SAMPLING_NAME
                and all(op[k]==v for k,v in variant(SAMPLING_NAME,'q4').items())
                and type(op['gain']) is int and op['gain']==SAMPLING_COUNTER.gain,'PAIRED_SAMPLER')
        return SAMPLING_COMPAT
    return row['public']


def _layered(index, task, *, recurrent=False):
    """Identify the adapter ABI in the wheel being reviewed, never from test responses."""
    if index is None or not hasattr(index, 'archive'):
        return False
    files=index.archive.namelist()
    if 'fault_injection/b3/service_layer_roles.py' not in files:
        return False
    if task=='q4-dp-text':
        return True
    if task!='q4-dp-cache':
        return False
    import ast
    tree,_=index.module('fault_injection/b3/service_cache_replica.py')
    sessions={node.name for node in tree.body if isinstance(node,ast.ClassDef)}
    return ('AliasSession' if recurrent else 'CacheSession') in sessions


def state_restore(index):
    if _layered(index,'q4-dp-cache',recurrent=True):
        return 'cache_replica:AliasSession.detach cache_replica:CacheSession.detach cache_replica:ReplicaAlias.retire'
    return 'cache_replica:ReplicaAlias.detach'


def references(row, index=None):
    task=row['task']
    key=_index_key(row)
    refs=[_REFS[task]]
    recurrent=key=='attention.alias_write_loss'
    if _layered(index,task,recurrent=recurrent):
        refs.append('layer_roles:paths layer_roles:text_axis')
        if _layered(index,'q4-dp-cache',recurrent=True):
            refs.append('layer_roles:axis_review layer_roles:reviewed projection_binding:geometry_delta')
            if task=='q4-dp-cache':
                refs.append('cache_replica:Inventory._slab_bind cache_replica:Inventory.live_slab '
                            'cache_replica:Inventory._shared_current qsa_pages:shared_names '
                            'qsa_pages:slab_partition qsa_pages:live_blocks')
        if task=='q4-dp-text':
            refs[0]=('text_replica:Inventory.current text_replica:verify_sites text_replica:ReplicaText.execute '
                     'text_replica:ReplicaText.prepare text_replica:ReplicaText._project '
                     'text_replica:ReplicaText._reader text:Q4Text.observe_branch text:Q4Text.observe_joint '
                     'text_replica:_Operand.record_read text_plan:text_plan text_plan:TextSession.select')
        else:
            refs.append('cache_replica:CacheSession._invoke cache_replica:CacheSession.attach '
                        'cache_replica:CacheSession.execute cache_replica:CacheSession._route '
                        'cache_replica:Inventory._bind qsa_pages:distinct_pools')
            if recurrent:
                refs.append('cache_replica:ReplicaAlias.run cache_replica:AliasSession._bind_shared '
                            'gdn:actual_entry gdn:library')
    if task in ('q4-dp-scales','q4-dp-persistent'):
        refs.append('qsa_replicas:verify_copies qsa_replicas:ProducerBinding._weights '
                    'projection_snapshots:SnapshotSet.restore')
        if row['target_filter'].get('layers'):
            refs.append('qsa_replicas:weight_paths')
    if task=='q4-dp-cache':
        refs.append('cache_replica:Inventory._after_decode cache_replica:after_decode '
                    'cache_replica:_Readback.prove '+state_restore(index)
                    if key=='attention.alias_write_loss' else
                    'cache_replica:ReplicaCache.stage cache_replica:ReplicaCache.finish_step '
                    'qsa_cache:QsaCache.independent qsa_cache:QsaCache.packed '
                    'qsa_state:MainWrite.before_read qsa_state:MainWrite.consumed')
    if task=='q4-ep-routes' and index is not None and hasattr(index,'archive') and any(
            getattr(n,'name',None)=='RouteLayers' for n in index.module('dcatpfi_tools/service_ep_route_call.py')[0].body):
        refs.append('~ep_route_call:RouteLayers.bind_layers ~ep_route_call:RouteLayers.source '
                    '~ep_scale:LayerHooks.visit ~ep_route:route_layers expert_layers:layer_prefix '
                    'expert_replica:verify_inputs')
    if task=='q4-dp-roles':
        if key!='sampling.noise_bias':
            refs.append('local_roles:_Scheduled.prepare')
            local='fault_injection/b3/service_local_roles.py'
            if index is not None and hasattr(index,'archive') and local in index.archive.namelist() and any(
                    getattr(n,'name',None)=='_DecoderSession' for n in index.module(local)[0].body):
                refs.append('local_roles:Inventory._bind_layers local_roles:_DecoderSession._begin '
                            'local_roles:_DecoderSession.attach local_roles:_DecoderSession.prepare '
                            'local_roles:_DecoderSession.execute layer_roles:paths layer_roles:axis_review '
                            'q4_row_extent:row_extent')
                refs.append('local_roles:ReplicaGate._group_read local_roles:ReplicaGate._finish_shared '
                            'gate_call:GateCall.finish_shared gate_ops:dispatch_rows'
                            if key=='activation.swiglu_precision' else
                            'local_roles:ReplicaMLP._produce local_roles:ReplicaMLP._read mlp:owners')
        refs.append({'activation.swiglu_precision':('local_roles:_GateRead.activation local_roles:_GateRead.down '
                                                  'local_roles:_GateRead.gathered'),
                     'sampling.noise_bias':'local_roles:ReplicaSampling.invoke local_roles:ReplicaSampling.consume',
                     'mlp.contribution_loss':'local_roles:_Residual.reader local_roles:_Residual.record_read'}[key])
    if task=='q4-dp-sum':
        source='fault_injection/b3/service_tp_replica.py'
        if index is not None and hasattr(index,'archive') and source in index.archive.namelist() and any(
                getattr(n,'name',None)=='SumLayers' for n in index.module(source)[0].body):
            refs.append('tp_site:_contract tp_site:_point tp_site:check_replica_sites '
                        'layer_roles:pack_points tp_replica:SumLayers.attach tp_replica:SumLayers.prepare '
                        'tp_replica:SumLayers._projection tp_replica:SumLayers._collective '
                        'tp_replica:SumLayers._read tp_replica:SumLayers.execute tp_replica:SumLayers.detach')
    if task=='q4-dp-attention':
        attention='fault_injection/b3/service_attention_replica.py'
        if index is not None and hasattr(index,'archive') and attention in index.archive.namelist() and any(
                getattr(n,'name',None)=='_AttentionLayers' for n in index.module(attention)[0].body):
            refs.append('layer_roles:paths layer_roles:pack_points layer_roles:unpack_points '
                        'local_roles:_DecoderSession.execute attention_replica:_AttentionLayers.prepare '
                        'attention_replica:_AttentionLayers._dispatch attention_replica:_AttentionLayers._complete')
            refs.append('attention_replica:DestinationLayers._readers attention_replica:DestinationLayers._combine'
                        if key=='attention.destination_misdirect' else
                        'attention_replica:ReplayLayers._readers attention_replica:ReplayLayers._gbsa')
        refs.append({'attention.destination_misdirect':('attention_replica:ReplicaDestination.attention '
                     'attention_replica:_DestinationRead.combine attention_replica:_DestinationRead.record_read'),
                     'attention.denominator_proxy':('attention_replica:ReplicaReplay.attention '
                     'attention_replica:_ReplayStep.consumed attention_replica:_ReplayStep.commit '
                     'attention_replica:ReplicaReplay.project')}[key])
    if task=='q4-dp-head' or (task=='q4-dp-roles' and key=='sampling.noise_bias'):
        refs.append('vocabulary_read:sample_rows')
        refs.append('vocabulary_site:check_path' if task=='q4-dp-head' else
                    'sampling_site:inspect_reader sampling_cdf:CategoricalRead.call '
                    'sampling_cdf:CategoricalRead.review')
    if task=='q4-dp-head' and key=='lm_head.vocabulary_collapse':
        refs.append('head_replica:_Lease.restore')
    return ' '.join(refs)


def operator_path(index, manifest, row):
    """Select the reviewed operation for this deployment, not every implementation of a name.

    Selection is checked against the sealed CLI export by the caller. The build
    map remains a source catalogue. These links cannot certify a runtime branch.
    """
    task=row['task']
    op=row['operation']
    mode=op['mode']
    routed=task in ('q4-ep-resident-codes','q4-ep-resident-scales')
    journal=task in ('q4-dp-persistent','q4-dp-scales')
    policy='RESTART_REQUIRED' if routed else 'BOUNDED_SNAPSHOT' if journal else 'ONLINE_CHECK_REQUIRED'
    require(row['recovery']==policy,'PAIRED_RECOVERY_DRIFT')
    route=index.references(references(row,index))
    def link(calculation, edges, *, kind='operation', **fields):
        require(calculation and set(calculation).issubset(index.functions.keys() | manifest['functions'].keys()),
                'UNBOUND_COMPUTATION')
        return dict(kind=kind,calculation=calculation,
                    context=sorted((set(edges)|set(route))-set(calculation)),**fields)

    if routed:
        # Resident.description verifies packed W4, both operands, non-SP. A
        # similarly named W8 list handler is not a reader of this deployment.
        links=manifest['expert_links']
        codes=task=='q4-ep-resident-codes'
        entry=links['packed_code' if codes else 'weight_scale']
        require(mode==('weight' if codes else 'weight_scale') and task==entry['task']
                and row['public']==entry['dedicated_command']
                and row['target_filter']=={'module_glob':'*.mlp.experts.routed_experts'}
                and row['rows']==([2] if codes else [21]),'RESIDENT_SCOPE')
        semantic=op['calculation']
        require((not codes or semantic==entry['semantic']) and
                (semantic['primitive'],semantic['version'])==(op['primitive_id'],op['semantic_version'])
                and semantic['parameter']=={'type':'int','value':op['gain']}
                and type(op['gain']) is int,'RESIDENT_OPERATION')
        relevant=links['common']+links['dedicated']['functions']+entry['writer']
        relevant+=index.references('reader_bindings:grouped_readers')
        relevant+=index.references('expert_domain:owner_domains expert_domain:Domain.check_call '
                                   'expert_scale_write:_BoundWrite.install expert_scale_write:_BoundWrite.verify')
        if codes:
            relevant+=entry['descriptor']
            calc=entry['computation']
        else:
            relevant+=index.references('expert_domain:Domain.scale_views expert_domain:Domain.scale_parts '
                       'expert_domain:Domain.scale_targets expert_encoding:scale_floats '
                       'expert_encoding:channel_groups expert_encoding:scale_words')
            calc=entry['calculation']
        return link(calc,relevant,kind='packed_w4_codes' if codes else 'packed_w4_scale_domains')

    if journal or task in ('q4-dp-queries','q4-ep-stack'):
        require(task!='q4-dp-scales' or mode=='weight_scale','SCALE_TASK')
        # dp_scales and dp_persistent both use dp_queries(), _weights and
        # SnapshotSet. Only dp_persistent accepts the explicit weight subset.
        protocol='q4-dp-persistent' if task=='q4-dp-scales' else task
        calc,shared,adapter=selection_sources('q4',protocol,mode)
        expert=task=='q4-ep-stack'
        require(row['target_filter'].get('module_glob')==(
                    '*.mlp.experts.routed_experts' if expert else '*.self_attn.*')
                and bool(row['target_filter'].get('layers'))==(journal and mode=='weight'),
                'OPERAND_SCOPE')
        if expert:
            # ColumnLayerSession.after obtains origins via the TP columns and
            # calls prepare_packet directly, not the old EP2 dispatch callback.
            adapter=('~dedicated_worker:projection_adapter ~ep_stack_call:ColumnLayerSession.selector '
                     '~ep_stack_call:ColumnLayerSession.before ~ep_stack_call:ColumnLayerSession.after '
                     '~ep_stack_call:ColumnLayerSession.observe ~ep_temporary:PacketSession.prepare_packet '
                     '~ep_temporary:PacketSession.consume ~ep_stack_call:review_step '
                     '~ep_stack_call:stack_packets ~ep_gather_return:check_returns expert_join:packets '
                     '~ep_route_call:GatherEdges.before_return ~ep_route_call:GatherEdges.after_return '
                     '~ep_route_call:GatherEdges.reduce_tp ~ep_route_call:GatherEdges.join '
                     'reader_bindings:grouped_readers')
        # The linear selection already includes separate_layers and project.
        if journal:
            adapter+=' qsa_prebound:ProducerBinding.step qsa_replicas:snapshot_copies'
        if not expert and mode=='shared_int8':
            calc+=' !quant_squeeze:_encode'
        if not expert and mode=='transfer':
            shared+=' projection:transform_projection'
        return link(index.references(calc),index.references(shared)+index.references(adapter),
                    kind='expert_packet' if expert else 'projection_snapshot' if journal else 'projection_input')

    variant,=[v for r in manifest['models']['q4'] for v in r['variants'] if v['name']==row['internal']]
    require(variant['mode']==mode and variant['public']==_index_key(row) and
            all(variant[k]==op[k] for k in ('primitive_id','semantic_version')),'PAIRED_IDENTITY')
    calc=variant['calculation']
    context=variant['shared_adapter']+variant['model_adapter']
    if mode=='tail_column':
        context+=index.references('qsa_state:MainWrite.tail_lease')
    if mode=='alias_lost_update':
        # The private state update and proof of the unchanged real destination
        # are a state transition. There is no scalar arithmetic to invent.
        require(task=='q4-dp-cache' and not calc,'ALIAS_SCOPE')
        calc=index.references('alias:private_window gdn:Q4Alias.update alias:confirm_shift')
        return link(calc,context+index.references('gdn:Readback.prove'),kind='state_transition')
    if task=='q4-ep-routes':
        # Forward (single-engine observed scores) is not the DP column path.
        context=variant['model_adapter']
    return link(calc,context)


# Approval concerns a deployment, its raw selector and a state. Both selectors
# emit the same effective label. Neither release identifiers nor report content
# select a review. The old 14-task table is deliberately independent.
COMBINED_REVIEWS = {
    'contract.1': {
        ('isolated-q4-2x2', None): {'commands': (9, 20, 11), 'contract_only': (21,)},
        ('isolated-q4-2x2', 'q4-combined'): {'commands': (9,)},
    },
    'startup.2': {
        ('isolated-q4-2x2', None): {'commands': (9, 20, 11), 'startup_read_only': (2, 21)},
        ('isolated-q4-2x2', 'q4-combined'): {'commands': (9,)},
    },
}
_OPERATIONS = {
    9: ('saturation', 'producer', 'release_private'),
    20: ('previous', 'borrowed_input', 'restore_borrowed_codes'),
    11: ('requant', 'producer', 'release_private'),
    2: ('weight', 'persistent_weight', 'RESTART_REQUIRED'),
    21: ('weight_scale', 'persistent_scale', 'RESTART_REQUIRED'),
}
_TARGETS = {
    'qkv': ('qsa', 'W8A8_DYNAMIC', 'q_gate_k_v', ['q_norm', 'k_norm', 'value', 'qsa']),
    'qsa_index': ('qsa', 'W8A8_DYNAMIC', 'index_or_fourth_slice', ['token_key', 'block_selection']),
    'experts': ('expert', 'W4A8_DYNAMIC', 'ep_owner_packed_int4', ['gate_up', 'activation', 'down', 'combine']),
}


def _reviewed_scope(doc, plan, profile, selector):
    from dcatpfi_tools import service_combined as product
    states = COMBINED_REVIEWS.get(plan, {}).get((profile, selector))
    require(states is not None, 'COMBINED_REVIEW')
    hooks = [callable(getattr(product, k, None)) for k in ('persistent_startup', 'assess_persistent')]
    require(all(ready == (plan == 'startup.2') for ready in hooks), 'COMBINED_REVIEW_API')
    selected = {}
    for state, numbers in states.items():
        for number in numbers:
            mode, unit, recovery = _OPERATIONS[number]
            matches = [c for c in doc['contracts'] if c['row'] == number and c['mode'] == mode]
            require(len(matches) == 1 and matches[0]['unit'] == unit
                    and matches[0]['name'] not in selected, 'COMBINED_CONTRACT')
            selected[matches[0]['name']] = (state, matches[0], recovery)
    return selected


def _read_only(selected):
    """Check W8/W4 descriptions independently of the CLI roster. No live binding is implied."""
    from fault_injection.b3 import service_combined_scales as scales
    from fault_injection.b3.service_quant_roles import W4_CODE, semantics
    from dcatpfi_tools.service_ep_resident import POLICY
    from .implementation_map import descriptor_digest

    startup = {n for n, (state, _, _) in selected.items() if state == 'startup_read_only'}
    if startup:
        from fault_injection.b3.service_persistent_spec import persistent_spec, PERSISTENT_NAMES
        require(len(startup) == len(PERSISTENT_NAMES) and startup == set(PERSISTENT_NAMES),
                'COMBINED_DISCOVERY_ROSTER')
    result = []
    for name, (state, contract, recovery) in selected.items():
        if state == 'commands':
            continue
        codes = contract['mode'] == 'weight'
        def branch(key, encoding, bits):
            op = semantics(key)
            require(op['unit'] == contract['unit'] and op['encoding_bits'] == bits
                    and type(op['parameter']['value']) is int, 'COMBINED_ENCODING')
            return dict(name=key, encoding=encoding, bits=bits, gain=op['parameter']['value'], version=op['version'])
        linear = branch(name, 'W8A8_DYNAMIC', 8 if codes else None)
        routed = branch(W4_CODE if codes else name, 'W4A8_DYNAMIC', 4 if codes else None)
        require(recovery == POLICY and contract['recovery'] == 'snapshot_with_readback'
                and linear['version'] == contract['version'] and linear['gain'] == contract['gain']
                and type(contract['gain']) is int, 'COMBINED_RECOVERY')
        expected = dict(name=name, row=contract['row'], public=contract['public'], mode=contract['mode'],
                        primitive=semantics(name)['primitive'], unit=contract['unit'], linear=linear, routed=routed,
                        recovery=recovery, counts_as_online_clean=False, restart_authorized=False,
                        qualification_granted=False)
        if state == 'startup_read_only':
            require(descriptor_digest(persistent_spec(name).describe()) == descriptor_digest(expected),
                    'COMBINED_DISCOVERY_CONTRACT')
        else:
            require(name == scales.SCALE_NAME and callable(scales.preflight) and callable(scales.capture),
                    'COMBINED_SCALE_CONTRACT')
        result.append(dict(expected, state=state, executable=False, binding=None, calls_observed=False))
    return result


def combined_export(directory, *, implementation, version, manifest, selector, plan='contract.1'):
    """Review an installed export. None means an absent task variable, never an inferred task."""
    import os
    from dcatpfi_tools import service_combined, service_dedicated_worker as worker
    from dcatpfi_tools.service_install import installed_files
    from fault_injection.b3 import service_combined_scope as scope
    from fault_injection.b3.service_catalogue import variant
    from . import paired_accept, paired_images
    from .implementation_map import descriptor_digest

    profile = os.environ.get('DCAT_DEDICATED_DP')
    require(os.environ.get('DCAT_DEDICATED_TASK') == selector and worker.combined()
            and os.environ.get('DCAT_SERVICE_PROFILE') == 'q4', 'COMBINED_SELECTOR')
    software = installed_files()
    require(implementation == software['sha256'] and version == software['version'], 'COMBINED_INSTALL')
    digest, doc = scope.installed()
    require(digest == manifest, 'COMBINED_MANIFEST')
    selected = _reviewed_scope(doc, plan, profile, selector)
    expected = [n for n, (state, _, _) in selected.items() if state == 'commands']
    read_only = _read_only(selected)
    rows, export = paired_accept.selected(directory, implementation, version)
    wire = (Path(directory) / 'commands.json').read_bytes()
    artifact = json.loads(wire)
    # Ordinary equality would let 1.0 stand in for the integer parameter 1.
    require(sha256(wire).hexdigest() == export['commands_sha256']
            and all(artifact[k] is False for k in ('control_enabled','field_elf_proven','qualification_granted'))
            and descriptor_digest(artifact['commands']) == descriptor_digest(rows),
            'COMBINED_COMMAND_DRIFT')
    by_name = {r['internal']: r for r in rows}
    require(len(rows) == len(by_name) and set(by_name) == set(expected) == set(worker.scope())
            and export['task'] == 'q4-combined' and export['entry'] == 'DEDICATED', 'COMBINED_ROSTER')
    entries = []
    for name in expected:
        _, contract, recovery = selected[name]
        row = by_name[name]
        site = service_combined.site(name)
        require(contract == dict(scope.temporary_contract(name), public=row['public'])
                and contract['recovery'] == recovery and site == f"q4.{contract['mode']}.combined.1"
                and row['rows'] == [contract['row']] and row['task'] == export['task']
                and paired_images.selection(row) is None
                and row['operation'] == dict(variant(name, 'q4'), gain=contract['gain'])
                and type(row['operation']['gain']) is type(contract['gain']), 'COMBINED_OPERATION')
        entries.append(dict(command=row, site=site, unit=contract['unit'], recovery=recovery))
    model = doc['models']['q4']
    targets = {item['role']: item for item in model['families']}
    kinds = model['geometry']['layer_types']
    require(model['model'] == 'q4' and len(model['families']) == len(targets) and targets.keys() == _TARGETS.keys()
            and len(kinds) == model['geometry']['num_hidden_layers']
            and set(kinds) <= {'full_attention', 'linear_attention'}, 'COMBINED_BRANCHES')
    layers = dict(qsa=[i for i, kind in enumerate(kinds) if kind == 'full_attention'], expert=list(range(len(kinds))))
    branches = defaultdict(list)
    for role, (branch, encoding, partition, readers) in _TARGETS.items():
        target = targets[role]
        require(target['format'] == encoding and target['partition'] == partition and target['readers'] == readers
                and layers[branch] and target['layers'] == layers[branch], 'COMBINED_TARGET')
        branches[branch].append(role)
    return dict(schema='paired-combined-export.1', plan=plan, selector=selector, profile=profile,
                manifest=digest, export=export, entries=entries, read_only=read_only,
                branches=dict(branches),
                targets=model['families'], producer=model['producer_binding'], qualification_granted=False)


def export_view(folder,build,installed):
    result=[]
    for task in sorted(_REFS):
        directory=folder/task
        doc=json.loads((directory/'commands.json').read_bytes())
        receipt=json.loads((directory/'export.json').read_bytes())
        data=(directory/'paired.cfe').read_bytes()
        require(doc['schema']=='paired-cfe.1' and doc['task']==task==receipt['task']
                and doc['profile']=='isolated-q4-2x2' and doc['version']==installed['version']
                and receipt['exit']==0 and receipt['recipes']==len(doc['commands'])
                and receipt['argv']==['dcatpfi-registry','export-cfe','--paired-field','--output',task]
                and receipt['entry']=='dcatpfi_tools.service_entry.registry'
                and not receipt['field_elf_proven'] and not receipt['qualification_granted']
                and doc['cfe_sha256']==sha256(data).hexdigest()==receipt['cfe_sha256']
                and installed['implementation']==doc['implementation']
                and not any(doc[k] for k in ('qualification_granted','control_enabled','field_elf_proven')),
                'EXPORT_PROVENANCE')
        actions(data,doc['commands'])
        doc.update(export=receipt,commands_sha256=sha256((directory/'commands.json').read_bytes()).hexdigest(),
                   literal=data.decode('utf8'))
        result.append(doc)
    require({d['task'] for d in result}=={x.name for x in folder.iterdir() if x.is_dir()}
            and build['sha256']==installed['installed_sha256'],'TASK_ROSTER')
    return result


def evidence(folder):
    """Link only the reviewed protocol, public name and both endpoint receipts.

    A reference retains its original build and topology, never a new verdict.
    """
    files={}
    refs=defaultdict(list)
    def read(path):
        data=(folder/path).read_bytes()
        files[path]=sha256(data).hexdigest()
        doc=json.loads(data)
        require(doc['qualification_granted'] is False,'HISTORICAL_SCOPE')
        return doc
    def note(task,public,doc):
        refs[task,public].append(doc)

    for task,path in (
        ('q4-dp-text','qprod172-review.json'),('q4-dp-cache','qprod175c-review.json'),
        ('q4-dp-roles','qprod175rb-review.json'),('q4-dp-attention','qprod177-review.json'),
        ('q4-dp-sum','qprod178-tp-entry.json'),('q4-ep-routes','qprod163-review.json'),
        ('q4-ep-stack','qprod113-review.json'),('q4-ep-stack','qprod154-review.json'),
        ('q4-dp-queries','qprod112-review.json'),('q4-dp-persistent','qprod153-review.json'),
        ('visual','qdpi57-cycles.json')):
        a=read(path)
        require(a.get('protocol',task)==task,'PRIOR_PROTOCOL')
        groups=defaultdict(dict)
        for i,cycle in enumerate(a.get('rows',a.get('cycles',()))):
            entry=cycle.get('entry',cycle.get('program'))
            by=groups[cycle['public']]
            require(entry not in by and cycle.get('state_restored',cycle.get('states_restored')) is True,
                    'PRIOR_PAIR')
            by[entry]=i
        for name,pair in groups.items():
            require(set(pair)=={'dcat','dcatpfi-registry'},'PRIOR_ENDPOINTS')
            endpoint_rows=[a.get('rows',a.get('cycles'))[i] for i in pair.values()]
            def identity(c):
                return (c.get('variant',c.get('name')),c.get('version',c.get('semantic_version')))
            declaration,={identity(item) for item in endpoint_rows}
            require(bool(declaration[0]),'PRIOR_VARIANT')
            ref=dict(source=path,archive=a['archive'],wheel=a['wheel'],indexes=pair,
                     internal=declaration[0],semantic_version=declaration[1],
                     source_array='rows' if 'rows' in a else 'cycles',
                     topology='DP1_TP2' if task=='q4-dp-sum' else 'DP2_TP1_EP2')
            if task=='q4-dp-cache' and name=='attention.alias_write_loss':
                require(a['native_after_decode'] and a['historical_refusals'],'PRIOR_GDN')
                ref.update(refresh='native_after_decode',earlier=a['historical_refusals'])
            if task=='q4-dp-cache' and name=='kv.misdirect.in_block':
                modes={item['mode'] for endpoint in endpoint_rows for item in endpoint['real_readers']}
                mode,=modes
                require(mode in ('misdirect_kv','misdirect_k'),'PRIOR_ADDRESS')
                ref.update(observed_mode=mode)
            if task=='q4-dp-sum':
                peaks=read('qprod178-peaks.json')
                require(peaks['archive']==a['archive'] and peaks['wheel']==a['wheel'],'PRIOR_PEAKS')
                ref.update(peaks='qprod178-peaks.json',native_proven=False)
            if task in ('q4-dp-persistent','q4-ep-routes'):
                x,y=[a['cycles'][i]['target_filter'] for i in pair.values()]
                require(x==y,'PRIOR_SCOPE')
                ref['filter']=x
            note(task,name,ref)
    history='vocab-history-dev175.json'
    for run,h in read(history)['windows'].items():
        path=run+'-review.json'
        review=read(path)
        require(h['review']==files[path] and set(h['modes'])=={'dcat','cfe'}
                and review['archive']==h['archive'],'PRIOR_HEAD')
        note('q4-dp-head',h['public'],dict(source=history,key=run,topology='DP1_TP2',
             wheel=h['installed_wheel'],archive=h['archive'],semantic_version=h['semantic'],
             primitive_id=h['primitive'],reader=h['reader']))
    return files,refs


def verify_images(verification,docs,build,installed):
    """Require independently installed CPU exports. Reject mixed receipts."""
    raw=Path(verification).read_bytes()
    audit=json.loads(raw)
    require(audit['commit']==build['commit'] and audit['wheel']==build['sha256']
            and audit['installed']==installed['implementation']
            and not any(audit[k] for k in ('qualification_granted','devices_used','field_elf_proven'))
            and set(audit['profiles'])=={'q2','q3'},'INSTALL_JOIN')
    expected=[dict(task=d['task'],argv=d['export']['argv'],exit=0,recipes=len(d['commands']),
                   actions=3*len(d['commands']),cfe_sha256=d['cfe_sha256'],
                   commands_sha256=d['commands_sha256']) for d in docs]
    ids=set()
    for check in audit['profiles'].values():
        result=check['cli_export']
        require(result['runs']==expected and result['installation']==audit['installed']
                and result['version']==installed['version'] and result['wheel']==audit['wheel']
                and check['image'] not in ids and not result['elf_executed']
                and not result['qualification_granted'] and not result['devices_used'],'EXPORT_JOIN')
        ids.add(check['image'])
    return dict(file=Path(verification).name,sha256=sha256(raw).hexdigest(),images=sorted(ids))


def report(root,artifacts,receipts,exports,build,installed,*,images):
    wheel=artifacts/build['wheel']
    raw=(artifacts/'mechanisms.json').read_bytes()
    m=json.loads(raw)
    require(sha256(raw).hexdigest()==build['dependencies']['mechanisms']['sha256']
            and sha256(wheel.read_bytes()).hexdigest()==build['sha256']==m['wheel']==installed['installed_sha256']
            and build['commit']==installed['commit'] and build['clean_builds']==2
            and m['scope']=='build_sources_only' and not m['qualification_granted']
            and installed['isolated'] and not installed['pythonpath'],'ARTIFACT_DRIFT')
    docs=export_view(exports,build,installed)
    matched=verify_images(images,docs,build,installed)
    files,refs=evidence(receipts)
    shared={v['name']:(r,v) for r in m['models']['q4'] for v in r['variants']}
    with ZipFile(wheel) as archive:
        index=Index(root,archive)
        control=index.references(_COMMON)
        for doc in docs:
            for row in doc['commands']:
                key=row['internal']
                op=row['operation']
                if key in shared:
                    original,v=shared[key]
                    require(original['row'] in row['rows'] and v['public']==_index_key(row)
                            and all(v[k]==op[k] for k in ('primitive_id','mode','semantic_version')),
                            'OPERATION_DRIFT')
                    row['contract']=dict(descriptor=v['descriptor'],reader_role=v['consumer_role'],
                                         calculation=v['calculation'])
                else:
                    packed=m['expert_links']['packed_code']
                    require(packed['task']==doc['task'] and op['calculation']==packed['semantic']
                            and op['calculation']['encoding_bits']==4 and row['rows']==[2],
                            'PACKED_DRIFT')
                    row['contract']=dict(calculation=packed['computation'],dedicated=packed['descriptor'])
                path=operator_path(index,m,row)
                row['contract']['calculation']=path['calculation']
                row['contract']['path_kind']=path['kind']
                row['reviewed_methods']=path['context']
                evidence_key=_index_key(row)
                history=refs.pop((doc['task'],evidence_key),[])
                for rec in history:
                    if evidence_key!=row['public']:
                        rec.update(historical_public=evidence_key,entry_renamed=True)
                    require(rec.get('internal',key)==key,'PRIOR_NAME')
                    rec['matching_version']=(rec['semantic_version']==op['semantic_version']
                                             if rec['semantic_version'] else None)
                    if 'primitive_id' in rec:
                        require(rec['primitive_id']==op['primitive_id'],'PRIOR_PRIMITIVE')
                    if 'observed_mode' in rec:
                        rec['same_address_scope']=rec['observed_mode']==op['mode']
                    if 'filter' in rec:
                        rec['same_declared_filter']=rec['filter']==row['target_filter']
                row['historical_only']=history
                row['actual_84']=dict(binding=None,dispatch=None,reader=None,recovery=None,elf=None)
        require(not refs,'HISTORY_UNLINKED')
    return dict(schema='paired-source-join.1',scope='reviewed_candidates_and_prior_receipts',
                profile='isolated-q4-2x2',commit=build['commit'],wheel=build['sha256'],
                machine_manifest=build['dependencies']['mechanisms'],base_scope=m['scope'],
                installed_exports=matched,common=control,functions=index.functions,files=index.files,prior=files,planning=starts(docs),
                exports=docs,devices_used=False,actual_84=False,qualification_granted=False)
