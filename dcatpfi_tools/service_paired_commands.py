"""Render a static sibling interface or a single declared service's paired inventory.

The selected manifest determines the static inventory. These
records grant no access. The controller still verifies the boot, exact target,
live readers, operation owner and the installed permission on every enable.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex

from . import service_dedicated_worker as worker
from .b3_public_names import service_public_names, resident_entry
from .records import digest, section
from .service_install import installed_files
from .service_replicas import require


# Exact spellings retained from the December 7 ELF receipts where public keys
# still match. No inference about support on another installation.
_LEGACY={
    'attention.paged_blocksize_tiling':'pfi_attn_blocksize_tiling',
    'attention.query_shape_tiling':'pfi_attn_query_shape_tiling',
    'matmul.fused_cast_boundary':'pfi_matmul_fused_cast',
    'projection.fp16_overflow':'pfi_proj_fp16_overflow',
    'weight.requant_bias':'pfi_weight_rq_bias',
    'logits.nan':'pfi_logits_nan',
    'sampling.noise_bias':'pfi_sample_noise_bias',
    'attention.alias_write_loss':'pfi_attn_alias_write_loss',
    'attention.denominator_proxy':'pfi_attn_denom_proxy',
    'projection.input_attenuation':'pfi_proj_in_attenuation',
    'projection.input_buffer_swap':'pfi_proj_in_buffer_swap',
    'projection.input_fp16_cast':'pfi_proj_in_fp16_cast',
    'kv.tail_corruption':'pfi_kv_tail_corrupt',
    'kv.key_quant.int4.token_post':'pfi_kv_key_quant_int4_8e7b7d',
}


# These two subtypes deliberately omit "_mix" in their host section.
_EFFECT_ALIASES = {
    'effect.script_mix.hangul': 'pfi_effect_script_hangul',
    'effect.script_mix.cyrillic': 'pfi_effect_script_cyrillic',
}
_SIBLING = '../precision_fi/dcatpfi-registry'
_ACTIONS = (('+','enable'), ('?','status'), ('-','disable'))


def alias(name):
    if name in _EFFECT_ALIASES:
        return _EFFECT_ALIASES[name]
    if name in _LEGACY:
        return _LEGACY[name]
    slug='pfi_'+name.replace('.','_')
    if len(slug)>29:
        slug=slug[:20]+'_'+hashlib.sha256(name.encode()).hexdigest()[:8]
    require(re.fullmatch('[a-zA-Z0-9_]+',slug),'FIELD_ALIAS')
    return slug


def standard_names():
    """The 44 primary operations and eight phenomena. Never infer a permit here."""
    from fault_injection.b3.service_catalogue import (
        CONTRACTS, PREVIOUS_SEED, SAMPLING_NAME, SAMPLING_COUNTER, TOPOLOGY_RUNTIME_ROWS)
    from .b3_public_names import service_commands
    from .effect_distribution import FINITE, NAN

    effects = {n: ('effects', 'finite' if n != NAN else 'diagnostic') for n in (*FINITE, NAN)}
    precision = {}
    primary = set()
    for name, entry in service_commands().items():
        op = entry['internal_name']
        if op not in CONTRACTS or op == PREVIOUS_SEED:
            continue
        # One section for row 24. Keep the alternate sampler explicit and
        # separate from this static table, never redirect to a different fault.
        if op == SAMPLING_NAME and name != 'sampling.' + SAMPLING_COUNTER.mode:
            continue
        precision[name] = ('precision', CONTRACTS[op].role.key)
        primary.add(entry['source_rows'][0])
    require(len(effects) == 8 and len(precision) == 44 and primary == TOPOLOGY_RUNTIME_ROWS
            and effects.keys().isdisjoint(precision), 'FIELD_CATALOGUE')
    by_alias = {}
    for canonical, (line, role) in (effects | dict(sorted(precision.items()))).items():
        label = alias(canonical)
        require(re.fullmatch(r'pfi_[a-z0-9_]{1,25}', label) and
                re.fullmatch(r'[a-z0-9_]+(?:\.[a-z0-9_]+)+', canonical), 'FIELD_ALIAS')
        require(label.casefold() not in by_alias, 'FIELD_ALIAS_COLLISION')
        by_alias[label] = (canonical, line, role)
    return by_alias


def export_sibling(directory):
    """Literal host actions, independent of a particular running model."""
    rows = []
    mapping = []
    for label, (name, line, role) in standard_names().items():
        actions = {verb: [_SIBLING, verb, name] for _, verb in _ACTIONS}
        rows.append(dict(alias=label, public=name, registry=actions))
        item=dict(alias=label, canonical=name, line=line, role=role)
        if line=='precision':
            from .b3_public_names import service_commands
            from fault_injection.b3.service_catalogue import describe
            entry=service_commands()[name]
            desc=describe(entry['internal_name'])
            item.update(rows=entry['source_rows'],title=desc['title'],fidelity=desc['fidelity'])
        mapping.append(item)
    data = render(rows)
    installed = installed_files()
    doc = dict(schema='dcat.cfe.sibling.1', version=installed['version'],
               implementation=installed['sha256'], registry=_SIBLING,
               cfe_sha256=hashlib.sha256(data).hexdigest(), aliases=mapping,
               aliases_sha256=digest(mapping), qualification_granted=False)
    dest = Path(directory)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (dest / 'cfe.cnf').open('xb') as f:
        f.write(data)
    with (dest / 'pfi_aliases.json').open('xb') as f:
        f.write((json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode())
    return dict(path=str(dest.resolve()), recipes=len(mapping), cfe_sha256=doc['cfe_sha256'],
                aliases_sha256=doc['aliases_sha256'], qualification_granted=False)


def _selection(name):
    if worker.ep_resident():
        from .service_ep_resident import FILTER
        return dict(FILTER)
    if worker.combined() or not worker.producers():
        return {}
    impl=worker.projection_adapter()
    if worker.dp_persistent() and name in impl.WEIGHTS:
        return impl.weight_filter(worker.dp_layers())
    return dict(impl.FILTER)


def _record(task,public,entry, *, family='q4'):
    from fault_injection.b3.service_catalogue import NATIVE_CONTRACTS as CONTRACTS, model_contract, variant, EXPERT_BIT
    from fault_injection.b3.service_persistent_spec import command_recovery
    from fault_injection.b3.service_quant_roles import W4_CODE, semantics
    name=entry['internal_name']
    if name==W4_CODE:
        op=semantics(name)
        spec=dict(primitive_id=op['primitive'],semantic_version=op['version'],
                  mode='weight',encoding_bits=op['encoding_bits'],gain=op['parameter']['value'])
    else:
        contract=model_contract(CONTRACTS[name],family)
        spec=dict(variant(name,family),gain=contract.gain)
    if spec['mode'] in ('weight','weight_scale'):
        spec['calculation']=semantics(name)
    target=_selection(name)
    require(not set(target)-{'module_glob','layers'},'FIELD_FILTER')
    options=[]
    for key in ('module_glob','layers'):
        if key in target:
            options.extend(['--'+key.replace('_','-'),target[key]])
    def actions(exe,selector,verbs):
        return {k:[exe,v,selector]+(options if k=='enable' else [])
                for k,v in zip(('enable','status','disable'),verbs,strict=True)}
    # The ELF sees only this short alias. The registry receives a literal
    # encoded public name, including for status and disable.
    from fault_injection.b3.service_catalogue import AUGUST_TITLES, fidelity
    primary=entry['source_rows'][0]
    return dict(task=task,alias=alias(public),public=public,internal=name,
                title=AUGUST_TITLES[primary],fidelity=fidelity(primary,spec['mode']),
                rows=entry['source_rows'],operation=spec,target_filter=target,
                recovery="NATIVE_RELOAD" if worker.settings() and spec['mode'] in (
                    'weight','weight_scale','expert_code_lsb','vocabulary_int8') else
                    "BOUNDED_SNAPSHOT" if name == EXPERT_BIT else command_recovery(name,resident=worker.ep_resident(),snapshot=worker.snapshot_task() or
                        bool(worker.settings() and spec['mode'] in ('weight','weight_scale'))),
                dcat=actions('dcat',public,('inject','query','clean')),
                registry=actions('dcatpfi-registry',section(public),('enable','status','disable')))


def records(names,*,resident_task=None):
    release=worker.selected_service()
    if release and release.request[-1] == 'native':
        from fault_injection.b3.service_catalogue import NATIVE_CONTRACTS as CONTRACTS, check_precision_ledger, JOINT_ONLY, EXPERT_BIT
        from fault_injection.b3.bindings.config import sampling_family
        from fault_injection.b3.service_catalogue import SAMPLING_NAME
        sample = sampling_family()
        allowed = worker.scope()
        rows = []
        for public, entry in sorted(service_public_names(model=sample).items()):
            if entry['internal_name'] not in allowed:
                continue
            require(public in names and resident_task is None, 'FIELD_SCOPE')
            family = sample if entry['internal_name'] == SAMPLING_NAME else release.release.family
            row = _record('model.1', public, entry, family=family)
            row['role'] = CONTRACTS[row['internal']].role.key
            rows.append(row)
        from fault_injection.b3.bindings.topology import pcp_declared
        from fault_injection.b3.bindings.adapters import floating_qsa
        if release.release.family=='dense' or pcp_declared() or floating_qsa(release.release.native_document):
            require({r['internal'] for r in rows}==set(allowed) and len(rows)==len(allowed)
                    and len({r['alias'] for r in rows})==len(rows),'FIELD_SCOPE')
        else:
            from fault_injection.b3.service_catalogue import TILING_NAMES, PATCH_NAMES
            from fault_injection.b3.bindings.declarations import applicability
            unavailable=[n for n in TILING_NAMES+PATCH_NAMES if
                         applicability(release.release.native_document,n)[0]=='not_applicable']
            check_precision_ledger([r for r in rows if r['internal'] != EXPERT_BIT],
                                   revision=2,unavailable=unavailable)
            require(len(rows)==len(allowed)==len(set(r['alias'] for r in rows)),'FIELD_SCOPE')
        return rows
    task='model.1' if release else worker.replay(label=True)
    if task is None and worker.combined():
        task='q4-combined'
    require(task and worker.paired_layout()==('q4',2)
            and os.environ.get('DCAT_SERVICE_PROFILE')=='q4'
            and (release or task=='visual' or worker.dp_text() or worker.dp_queries() or
                 worker.ep_routes() or worker.ep_layers() or worker.ep_resident()),'FIELD_LAYOUT')
    worker.check_paired_mode()
    require((not worker.ep_resident() and resident_task is None
             and not os.environ.get('DCAT_DEDICATED_RECOVERY')) or
            (worker.ep_resident() and resident_task==task
             and os.environ.get('DCAT_DEDICATED_RECOVERY')=='RESTART_REQUIRED'),
            'FIELD_RECOVERY')
    require(worker.dp_persistent() or not os.environ.get('DCAT_DP_WEIGHT_LAYERS'),'FIELD_LAYERS')
    scope=worker.scope()
    sources=([resident_entry(task)] if worker.ep_resident() else service_public_names(model='q4').items())
    selected=[(k,v) for k,v in sources if v['internal_name'] in scope]
    require(len(scope)>0 and len(scope)==len(set(scope))==len(selected)
            and {v['internal_name'] for k,v in selected}==set(scope)
            and all(k in names for k,v in selected),'FIELD_SCOPE')
    rows=[_record(task,k,v) for k,v in sorted(selected)]
    if release:
        from fault_injection.b3.service_catalogue import CONTRACTS, check_precision_ledger
        for row in rows:
            row['role']=CONTRACTS[row['internal']].role.key
        check_precision_ledger(rows)
        archive=worker._archive.get()
        if archive is not None:
            return archive.collection(rows)
    require(len({r['alias'].lower() for r in rows})==len(rows),'FIELD_ALIAS_COLLISION')
    return rows


def render(rows):
    blocks=[]
    for row in rows:
        lines=['['+row['alias']+']','mechanism = '+row['public']]
        for marker,key in _ACTIONS:
            argv=row['registry'][key]
            literal=shlex.join(argv)
            require(not any(c in literal for c in '#$\r\n') and shlex.split(literal)==argv,
                    'FIELD_CFE_LITERAL')
            lines.append(marker+' = '+literal)
        blocks.append('\n'.join(lines))
    return ('\n\n'.join(blocks)+'\n').encode()


def export(directory,names,*,resident_task=None):
    records_for_task=records(names,resident_task=resident_task)
    installed=installed_files()
    data=render(records_for_task)
    doc=dict(schema='paired-cfe.1',profile='isolated-q4-2x2',task=records_for_task[0]['task'],
             version=installed['version'],implementation=installed['sha256'],
             cfe_sha256=hashlib.sha256(data).hexdigest(),commands=records_for_task,
             qualification_granted=False,field_elf_proven=False,control_enabled=False)
    release=worker.selected_service()
    if release:
        doc.update(task='model.1',model_release=release.receipt)
        if release.request[-1] == 'native':
            doc['profile'] = release.release.profile
            from fault_injection.b3.bindings.declarations import catalogue
            from fault_injection.b3.bindings.topology import pcp_size,pcp_declared
            size=pcp_size()
            if pcp_declared() and size==1:  # legacy offline PCP-only manifest
                size=2
            doc['applicability']=catalogue(release.release.native_document,pcp_size=size)
    destination=Path(directory)
    destination.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (destination/'commands.json').open('xb') as f:
        f.write((json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode())
    with (destination/'paired.cfe').open('xb') as f:
        f.write(data)
    return dict(path=str(destination.resolve()),recipes=len(records_for_task),task=doc['task'],
                cfe_sha256=doc['cfe_sha256'],qualification_granted=False,field_elf_proven=False)
