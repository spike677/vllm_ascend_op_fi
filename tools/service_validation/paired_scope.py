"""Offline scope accounting for the reviewed Qwen4 deployment.

Use checkpoint keys only as a denominator for the producer/reader mapping.
A key is not a physical write, a grant, a scheduled row or a qualified result.
"""
from hashlib import sha256
import json

from .contract_trace import need, unique

TARGET_PATH='fault_injection/b3/projection_targets.json'
# Reviewed product resources, independent of upstream source fingerprints.
TARGET_DIGEST='c5b1470f5decb08b07afbb836d3ce9e778f4abbd72b4f9a372945f5418a616e5'
BINDING_DIGEST='e1337848022bafc453f67b3ae8e669e8549265f90fc07d37682a6d20ada40a98'


GROUP_DIGEST='3b8a268866a8dfcfd4b3c40f7f6160312000b674a7346a717c9d96015479842d'
# dev201 retains both logical roles. Only the two declared modes allow
# one joint projection to supply both, never infer this from a file name.
JOINT_DIGEST='7d05424ccbb770ca831022aaf54325469d258e62fce4c98b92a0354e8bcdcfbf'


# Same reviewed placement and widths. The extra previous_scale contract
# is a separate TP2 capture, with no added field command or grant.
PREVIOUS_SCALE_DIGEST='e483052ff7e35186ef74cef7663cba22a25fbfdd331dad6e5360e75d14262bb4'


# August public rows and two additional single-linear reference contracts.
NATIVE_PROJECTION_DIGEST='458a2bc31bb56e14b124b19c28a54f794848d12f04a25122959b219d37d49938'
TILING_DIGEST='755cec1be7e6434c110b3dbbec202fe49833304b154beb3fa52f99d2a210a23f'
AUGUST_DIGEST='c25c1da833e221c523daf77c7c0020d4ba9a7cadd790b9ae946058065b869d23'


def wheel_software(wheel):
    """Match the installation identity used by Worker and archived run reviews."""
    from dcatpfi_tools.service_install import ROOTS, WITNESS
    names=wheel.namelist()
    need(len(names)==len(set(names)),'WHEEL_DUPLICATE')
    files={n:sha256(wheel.read(n)).hexdigest() for n in names
           if n.endswith('.py') and (n.split('/')[0] in ROOTS or n.startswith(WITNESS))}
    return files,sha256(repr(sorted(files.items())).encode()).hexdigest()


def selected_map(wheel, selection):
    """Check the current read-only selection independently of sealed Q4 task reports."""
    from dcatpfi_tools.service_install import installed_files
    from fault_injection.b3 import service_projection_plan as plans
    from fault_injection.b3.service_model_manifest import Selection
    need(type(selection) is Selection,'MODEL_SELECTION')
    _,software=wheel_software(wheel)
    need(software==installed_files()['sha256'],'MODEL_SOFTWARE')
    resources={}
    for file in (plans.RESOURCE,'layer_roles.json'):
        actual=sha256(wheel.read('fault_injection/b3/'+file)).hexdigest()
        need(actual==plans.checked_resource(file)[0],'MODEL_RESOURCE')
        resources[file]=actual
    plan=selection.document['projection']
    axes=plans.branch_axes(plan)
    return dict(software=software,resources=resources,release=selection.reference(),
                branches=[dict(adapter=k,logical_targets=len(v)) for k,v in axes.items()],
                logical_targets=sum(map(len,axes.values())),live_authority=None,
                installed_on_workers=False,calls_observed=False,qualification_granted=False)


def model_map(wheel):
    raw=wheel.read(TARGET_PATH)
    measured=sha256(raw).hexdigest()
    need(measured in (TARGET_DIGEST,BINDING_DIGEST,GROUP_DIGEST,JOINT_DIGEST,PREVIOUS_SCALE_DIGEST,AUGUST_DIGEST,TILING_DIGEST,NATIVE_PROJECTION_DIGEST),'REVIEW_PREBOUND_MAP')
    families=json.loads(raw)['models']['q4']['families']
    by_role=unique(families,lambda item:item['role'],'DUPLICATE_FAMILY')
    need(set(by_role)=={'qkv','qsa_index','experts'} and
         by_role['qkv']['layers']==by_role['qsa_index']['layers'],'REVIEW_ROLES')
    for item in families:
        layers=item['layers']
        need(layers==sorted(set(layers)) and all(type(x) is int and x>=0 for x in layers)
             and len(layers)*len(item['components'])*item['experts']==item['weights']
             and item['readers'],'REVIEW_KEY_COUNT')
    return dict(path=TARGET_PATH,sha256=measured,roles=by_role,
                unit='checkpoint_weight_key',physical_writers=None,
                keys=sum(f['weights'] for f in families))


def projection(edge,row,mapping):
    """Describe the sealed task, never use this result as a runtime selector."""
    op=row['operation']
    selection=row['target_filter']
    routed=row['task'] in {'q4-ep-stack','q4-ep-resident-codes','q4-ep-resident-scales'}
    need(routed or row['task'] in {'q4-dp-queries','q4-dp-persistent','q4-dp-scales'},
         'PROJECTION_TASK')
    need(selection.get('module_glob')==('*.mlp.experts.routed_experts' if routed else '*.self_attn.*')
         and edge['primitive']==op['primitive_id'] and edge['version']==op['semantic_version']
         and edge['parameter']==dict(type=type(op['gain']).__name__,value=op['gain'])
         and ('calculation' not in op or op['calculation']==edge),'PROJECTION_EDGE')
    bits=edge['encoding_bits']
    if edge['unit']=='persistent_weight':
        need(bits==(4 if routed else 8),'PACKING_DOMAIN')
    restricted=not routed and edge['unit']=='persistent_weight'
    need(set(selection)==({'module_glob','layers'} if restricted else {'module_glob'}),
         'EXPLICIT_LAYER_DOMAIN')
    families=mapping['roles']
    keys=('experts',) if routed else ('qkv','qsa_index')
    layers=families[keys[0]]['layers']
    chosen=[int(x) for x in selection['layers'].split(',')] if restricted else layers
    need(chosen and chosen==sorted(set(chosen)) and set(chosen)<=set(layers) and
         (not restricted or ','.join(map(str,chosen))==selection['layers']),'SELECTED_LAYERS')
    count=sum(families[k]['weights'] for k in keys)
    selected=count//len(layers)*len(chosen)
    opaque=routed and edge['unit']=='producer'
    # RoutedInput.apply constructs an opaque W2 reader for a fused W13 producer.
    # Never turn a reader of a private pair into proof of a W2 FP producer.
    boundaries=(['w13'] if opaque else ['w13','w2']) if routed else list(keys)
    unavailable=0
    if opaque:
        family=families['experts']
        need(family['components']==['gate_proj','up_proj','down_proj'],'GROUPED_W2_MAPPING')
        unavailable=len(chosen)*family['experts']
    return dict(families=list(keys),family_keys=count,selected_layers=chosen,
                excluded_layers=sorted(set(layers)-set(chosen)),excluded_keys=count-selected,
                selected_keys=selected,boundary_keys=selected-unavailable,
                opaque_down_projection_keys=unavailable,boundaries=boundaries,
                dynamic_checks=(['actual_ep_owners','local_slice','dispatch_and_return',
                                 'live_expert_slots','physical_aliases'] if routed else
                                ['separate_index','shared_or_independent_input','physical_aliases',
                                 'ordered_reader_calls','fourth_slice_excluded']),
                installation=None,live_authority=None,actual_84=None)


def observed(review,ref,row,scope):
    """Use each original review within its own deployment and operation."""
    need(review['archive']==ref['archive'] and review['wheel']==ref['wheel']
         and not review['qualification_granted'],'OBSERVATION_IDENTITY')
    cycles=[c for c in review['cycles'] if c['public']==row['public']]
    by_program=unique(cycles,lambda c:c['program'],'DUPLICATE_PROGRAM')
    need(set(by_program)=={'dcat','dcatpfi-registry'},'DUAL_OBSERVATION')
    result={}
    for prog,c in by_program.items():
        need(c['variant']==row['internal'] and c['version']==row['operation']['semantic_version']
             and c.get('target_filter',review['scope'])==row['target_filter']
             and not c['qualification_granted'],'DIFFERENT_OBSERVATION')
        receipt={k:c[k] for k in ('hits','readers','change_on_all_paths','states_restored',
                                  'changed','restored_equal','generation')}
        for key in ('hits','readers'):
            expected=c[key]
            values=[wave[key] for wave in c['waves']]
            need(expected and all(len(v)==len(expected) and all(type(i) is int and i>=0 for i in v)
                                  for v in values) and
                 [sum(column) for column in zip(*values,strict=True)]==expected,'WAVE_INCREMENTS')
        # A positive increment does not by itself establish the qualifying
        # cross-request encoding intersection or effect of a specific request.
        receipt['hit_waves']=[i for i,w in enumerate(c['waves']) if any(w['hits'])]
        receipt['matched_request_effect']=None
        if 'experts' in scope['families']:
            paths=c['paths']
            layers=[int(p.split('.layers.',1)[1].split('.',1)[0]) for p in paths]
            need(sorted(layers)==scope['selected_layers'] and
                 c['admitted_roles']==scope['boundaries'],'OBSERVED_EXPERT_PATHS')
            receipt.update(layers=len(layers),admitted_roles=c['admitted_roles'],
                           all_experts_observed=c['all_experts_observed'],
                           active_source_tokens=c['source_tokens'],remote_to_idle=c['remote_to_idle'],
                           routed_between_engines=c['stack_cross_engine'])
        else:
            need(c['binding_coverage']==len(scope['boundaries'])*len(scope['selected_layers']),
                 'OBSERVED_QSA_COUNT')
            receipt['binding_coverage']=c['binding_coverage']
        result[prog]=receipt
    return result


def attach(root,manifest,commands,rows,mapping):
    """Separate logical defaults from the compatible reviewed tasks.

    The W4 code-offset definition is distinct from the W8 definition. Do not
    add checkpoint counts across alternative tasks that cover the same roles.
    """
    edges=dict(manifest['projection_edges'])
    packed=manifest['expert_links']['packed_code']
    w4,=[r['internal'] for r in commands if r['task']==packed['task']]
    need(w4 not in edges,'W4_ALIAS')
    edges[w4]=packed['semantic']
    covered={}
    cache={}
    for item in commands:
        name=item['internal']
        if name not in edges:
            continue
        key=item['task'],item['public']
        row=rows[key]
        scope=projection(edges[name],row,mapping)
        item['projection']=scope
        known=covered.setdefault(name,set())
        known.update(scope['families'])
        for ref in item['receipts']:
            path=root/ref['source']
            if path not in cache:
                cache[path]=json.loads(path.read_bytes())
            ref['blue_observation']=observed(cache[path],ref,row,scope)
    need(set(covered)==set(edges),'UNMAPPED_PROJECTION')
    defaults={}
    for k,e in edges.items():
        roles=[role for role,info in mapping['roles'].items()
               if e['encoding_bits'] is None or info['format'].startswith('W%dA'%e['encoding_bits'])]
        need(roles and set(roles)==covered[k],'UNMAPPED_FAMILY')
        defaults[k]=dict(semantic=e,default='all_applicable_positions',
                         local_rule='explicit_narrowing_only_no_implicit_fallback',
                         candidate_families=roles,
                         required_runtime= ['bound_once_per_generation','recheck_dispatch',
                                            'unique_writer','every_effective_reader','restore_and_audit'])
    return dict(model=mapping,defaults=defaults,actual_84=None,qualification_granted=False)

def layer_extent(history, model='q4'):
    """Cross-reference original, single-layer receipts against a recorded decoder axis.

    This is an offline review. Only the Worker can attest a live axis, readers and authorization.
    """
    from fnmatch import fnmatchcase
    from fault_injection.b3 import service_layer_roles as roles
    from fault_injection.b3.service_catalogue import CONTRACTS, describe
    from fault_injection.b3.service_projection_binding import effective_geometry
    from fault_injection.b3.service_projection_plan import installed

    digest, declared = installed()
    plans = declared['models'][model]
    axis = effective_geometry(model, plans['geometry'], 'qwen4_exp_text')['layer_types']
    need(history['model'] == model and history['qualification_granted'] is False, 'LAYER_HISTORY')
    seen = set()
    coverage = {}
    for i, item in enumerate(history['observations']):
        name = item['variant']
        spec = CONTRACTS[name]
        contract = describe(name, model)
        meta = history['windows'][item['window']]
        key = item['window'], item['entry'], item['generation']
        need(key not in seen and all(item[k] == contract[k] for k in (
             'row', 'primitive_id', 'semantic_version', 'role', 'mode', 'consumer')), 'LAYER_IDENTITY')
        seen.add(key)
        point = coverage.setdefault(name, dict(row=contract['row'], role=spec.role.key,
            reader=spec.role.reader(model), unit='candidate_module_only', candidates=list(roles.paths(
                model, spec.role, axis)), historical_sites=[], observations=[], authorized=None,
            current_consumption=None, qualification_granted=False))
        layer = item['layer']
        need(type(layer) is int and 0 <= layer < len(axis) and item['state_restored'] is True
             and [p['rank'] for p in item['per_rank']] == meta['members'], 'LAYER_ORIGIN')
        target = item.get('target_filter', {}).get('module_glob', item['site'])
        sites = [s for s in point['candidates'] if fnmatchcase(s, target)]
        need(len(sites) == 1 and sites[0].startswith(
            f"{roles.rules()[1][model]['root']}.{layer}."), 'LAYER_POSITION')
        if sites[0] not in point['historical_sites']:
            point['historical_sites'].append(sites[0])
        point['observations'].append(i)
    for point in coverage.values():
        point['outside_historical_sites'] = [s for s in point['candidates'] if s not in point['historical_sites']]
    return dict(manifest=digest, roles=roles.rules()[0], deployment=plans['scope'], variants=coverage,
                historical_only=True, qualification_granted=False, devices_used=False)
