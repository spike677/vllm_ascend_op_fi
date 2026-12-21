"""Render the legacy no-argument ELF grammar for ONE declared paired service.

Layout and task are inputs to the installed program, never admission. These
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
from .records import section
from .service_install import installed_files
from .service_replicas import require


# Exact spellings retained from the December 7 ELF receipts where public keys
# still match. No inference about support on another installation.
_LEGACY={
    'weight.requant_bias':'pfi_weight_rq_bias',
    'logits.nan':'pfi_logits_nan',
    'sampling.noise_bias':'pfi_sample_noise_bias',
    'attention.alias_write_loss':'pfi_attn_alias_write_loss',
    'attention.denominator_proxy':'pfi_attn_denom_proxy',
    'projection.input_attenuation':'pfi_proj_in_attenuation',
    'projection.input_buffer_swap':'pfi_proj_in_buffer_swap',
    'kv.tail_corruption':'pfi_kv_tail_corrupt',
    'kv.key_quant.int4.token_post':'pfi_kv_key_quant_int4_8e7b7d',
}


def alias(name):
    if name in _LEGACY:
        return _LEGACY[name]
    slug='pfi_'+name.replace('.','_')
    if len(slug)>29:
        slug=slug[:20]+'_'+hashlib.sha256(name.encode()).hexdigest()[:8]
    require(re.fullmatch('[a-zA-Z0-9_]+',slug),'FIELD_ALIAS')
    return slug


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


def _record(task,public,entry):
    from fault_injection.b3.service_catalogue import CONTRACTS, model_contract, variant
    from fault_injection.b3.service_persistent_spec import command_recovery
    from fault_injection.b3.service_quant_roles import W4_CODE, semantics
    name=entry['internal_name']
    if name==W4_CODE:
        op=semantics(name)
        spec=dict(primitive_id=op['primitive'],semantic_version=op['version'],
                  mode='weight',encoding_bits=op['encoding_bits'],gain=op['parameter']['value'])
    else:
        contract=model_contract(CONTRACTS[name],'q4')
        spec=dict(variant(name,'q4'),gain=contract.gain)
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
    return dict(task=task,alias=alias(public),public=public,internal=name,
                rows=entry['source_rows'],operation=spec,target_filter=target,
                recovery=command_recovery(name,resident=worker.ep_resident(),snapshot=worker.snapshot_task()),
                dcat=actions('dcat',public,('inject','query','clean')),
                registry=actions('dcatpfi-registry',section(public),('enable','status','disable')))


def records(names,*,resident_task=None):
    task=os.environ.get('DCAT_DEDICATED_TASK')
    if task is None and worker.combined():
        task='q4-combined'
    require(task and worker.paired_layout()==('q4',2)
            and os.environ.get('DCAT_SERVICE_PROFILE')=='q4'
            and (task=='visual' or worker.dp_text() or worker.dp_queries() or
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
    # Retain the collection protocol label per route. It is never a
    # substitute for the declaration and must not be set on the server.
    rows=[_record(worker.selected_local(v['internal_name']) or worker.selected_route(v['internal_name']) or task,k,v)
          for k,v in sorted(selected)]
    require(len({r['alias'].lower() for r in rows})==len(rows),'FIELD_ALIAS_COLLISION')
    return rows


def render(rows):
    actions=(('+','enable'),('?','status'),('-','disable'))
    blocks=[]
    for row in rows:
        lines=['['+row['alias']+']','mechanism = '+row['public']]
        for marker,key in actions:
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
    destination=Path(directory)
    destination.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (destination/'commands.json').open('xb') as f:
        f.write((json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n').encode())
    with (destination/'paired.cfe').open('xb') as f:
        f.write(data)
    return dict(path=str(destination.resolve()),recipes=len(records_for_task),task=doc['task'],
                cfe_sha256=doc['cfe_sha256'],qualification_granted=False,field_elf_proven=False)
