"""Compile reviewed decoder projection families from checkpoint metadata only.

Development command. It does not load tensor contents, model code or a runner.
Every logical weight and its companion entries must reconcile exactly once.
"""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys

from dcatpfi_tools.b3_public_names import service_public_names
from fault_injection.b3.service_projection_plan import contract_rows, geometry, check, producer_binding
from .artifact_comparison import inventory, read, signature


def sharing(cfg):
    n = cfg['num_hidden_layers']
    kv, idx = cfg['kv_source_layer_ids'], cfg['index_source_layer_ids']
    pivot = cfg['candidate_source_layer_id']
    ratios = cfg['compress_ratios'][:n]
    for seq in (kv, idx):
        check(seq and seq == sorted(set(seq)) and all(type(i) is int and 0 <= i < n for i in seq),
              'SHARING_SOURCES')
    check(len(ratios)==n and all(type(i) is int and i>=0 for i in ratios)
          and type(pivot) is int and pivot in idx and set(kv) <= set(idx)
          and all(ratios[i] for i in idx), 'SHARING_RATIO')
    sources, owners = {}, {}
    last_kv = last_index = None
    for layer, ratio in enumerate(ratios):
        if layer in kv:
            last_kv = layer
            owners[layer] = dict(source=layer, readers=[])
        if layer in idx:
            last_index = layer
            sources[layer] = dict(source=layer, kv_source=last_kv, ratio=ratio, topk_readers=[],
                                  produces_candidates=layer==pivot,
                                  candidate_source=pivot if layer>pivot else None)
        if not ratio:
            continue
        check(last_kv is not None and last_index is not None
              and ratios[last_kv] == ratio == ratios[last_index], 'SHARING_GAP')
        owners[last_kv]['readers'].append(layer)
        sources[last_index]['topk_readers'].append(layer)
    return dict(kv=list(owners.values()), indices=list(sources.values()),
                candidates=dict(source=pivot, readers=[i for i in idx if i>pivot],
                                topk_blocks=cfg['candidate_topk_blocks'], block_size=cfg['candidate_block_size']),
                topk=cfg['index_topk'])


MICRO_METADATA = {
    'config.json':'5513c7f49b4bc3d5bb51619171e3ba710a71532a5cf7084b3c7ca6df6af656da',
    'quant_model_description.json':'09fe943ab18c0bef32d3795e2d7359ae7fab5285f0ad83cf2de2b99fc1c55afa',
}


def compile_model(model, folder, *, development_dummy=False):
    report, metadata, _ = inventory(folder)
    cfg, q, idx = metadata['text'], metadata['quant'], metadata['weight_map']
    shape = geometry(model, cfg)
    n = shape['num_hidden_layers']
    if development_dummy:
        check(model=='v41' and report['raw_sha256']==MICRO_METADATA and not idx
              and report['weight_index'] is None and report['index_audit']['status']=='no_index'
              and not report['index_audit']['unrecognized'], 'UNVERIFIED_DUMMY')
    else:
        check(idx and not report['index_audit']['unrecognized'], 'MISSING_OR_UNKNOWN_INDEX')
    weights = {k:v for k,v in q.items() if k.endswith('.weight')}
    check((development_dummy or set(weights)<=set(idx)) and set(weights.values()) <= {'FLOAT','W4A8_DYNAMIC','W8A8_DYNAMIC'},
          'UNKNOWN_WEIGHT')
    dynamic = {k:v for k,v in weights.items() if v!='FLOAT'}
    used, auxiliary, ports = set(), set(), []
    layers = list(range(n))

    def add(role, which, template, suffixes, fmt, partition, readers, *, count=1):
        check(which and type(count) is int and count>0, 'EMPTY_FAMILY')
        keys = []
        for i in which:
            for expert in range(count):
                for suffix in suffixes:
                    name = template.format(layer=i, expert=expert)+suffix
                    key = name+'.weight'
                    check(key not in used and dynamic.get(key) == fmt, 'WEIGHT_ROLE '+key)
                    used.add(key)
                    parts = ['weight','weight_scale','weight_offset']
                    if fmt == 'W4A8_DYNAMIC':
                        parts.append('scale_bias')
                    for part in parts:
                        item = name+'.'+part
                        check(q.get(item)==fmt and (development_dummy or item in idx) and item not in auxiliary,
                              'COMPANION '+item)
                        auxiliary.add(item)
                        if not development_dummy:
                            keys.append((item,idx[item]))
        ports.append(dict(role=role,layers=which,format=fmt,partition=partition,readers=readers,
                          checkpoint_prefix=template,components=suffixes,experts=count,
                          weights=len(which)*count*len(suffixes),indexed_keys=len(keys),
                          key_to_shard_sha256=signature(keys) if keys else None))

    if model == 'q4':
        types = cfg['layer_types']
        check(len(types)==n and set(types)<={'linear_attention','full_attention'}, 'LAYER_TYPES')
        full = [i for i,t in enumerate(types) if t=='full_attention']
        root = 'model.language_model.layers.{layer}.'
        add('qkv',full,root+'self_attn.', ['q_proj','k_proj','v_proj'], 'W8A8_DYNAMIC',
            'q_gate_k_v', ['q_norm','k_norm','value','qsa'])
        add('qsa_index',full,root+'self_attn.indexer.', ['index_qk_proj'], 'W8A8_DYNAMIC',
            'index_or_fourth_slice',['token_key','block_selection'])
        add('experts',layers,root+'mlp.experts.{expert}.', ['gate_proj','up_proj','down_proj'],
            'W4A8_DYNAMIC','ep_owner_packed_int4',['gate_up','activation','down','combine'],
            count=cfg['num_experts'])
        graph = None
    else:
        graph = sharing(cfg)
        root = 'layers.{layer}.'
        add('query',layers,root+'attn.', ['wq_b'], 'W8A8_DYNAMIC',
            'column_parallel',['query_rope','mla'])
        add('index_query',cfg['index_source_layer_ids'],root+'attn.indexer.', ['wq_b'],
            'W8A8_DYNAMIC','replica',['index_query_rope','quantize_query','qli','prepare_indexer_indices','mla'])
        add('shared_gate_up',layers,root+'ffn.shared_experts.', ['w1','w3'], 'W8A8_DYNAMIC',
            'shared_or_merged',['activation','shared_down'])
        add('shared_down',layers,root+'ffn.shared_experts.', ['w2'], 'W8A8_DYNAMIC',
            'shared_or_merged',['shared_add'])
        add('experts',layers,root+'ffn.experts.{expert}.', ['w1','w3','w2'],
            'W4A8_DYNAMIC' if development_dummy else 'W8A8_DYNAMIC',
            'ep_owner_packed_int4' if development_dummy else 'ep_owner',
            ['gate_up','activation','down','combine'],count=cfg['n_routed_experts'])
    deferred = {k for k in dynamic if model=='v41' and k.startswith('mtp.')}
    check(used | deferred == set(dynamic) and not (used & deferred), 'UNCOVERED_WEIGHT')
    expected = {k for k,v in q.items() if type(v) is str and v in ('W4A8_DYNAMIC','W8A8_DYNAMIC')
                and '.' in k and not (model=='v41' and k.startswith('mtp.'))}
    check(auxiliary==expected,'ORPHAN_QUANT_KEY')
    if development_dummy:
        return dict(model=model,scope='development_dummy',metadata=report['raw_sha256'],
                    weight_map=None,geometry=shape,sharing=graph,families=ports,
                    dynamic_weights=len(used),formats=dict(Counter(dynamic[k] for k in sorted(used))),
                    indexed_dynamic=0,declared_operands=len(auxiliary),mtp_deferred=len(deferred),
                    floating_weights=len(weights)-len(dynamic))
    outside = set(idx)-set(q)
    check(all(k.endswith(('.weight','.scale')) and q.get(k.rsplit('.',1)[0]+'.quant_type')=='INT8_SYM'
              and ('.ple.ple_embedding.ngram_embedding.' in k if model=='q4' else '.engram.embed.' in k)
              for k in outside), 'UNCLASSIFIED_INDEX')
    return dict(model=model, scope='public_candidate_not_field' if model=='v41' else 'blue_reference',
                metadata=report['raw_sha256'], weight_map=report['weight_index']['map_sha256'],
                geometry=shape, sharing=graph, families=ports, dynamic_weights=len(used),
                formats=dict(Counter(dynamic[k] for k in sorted(used))), indexed_dynamic=len(auxiliary),
                mtp_deferred=len(deferred), other_embedding_entries=len(outside),
                other_embedding_sha256=signature(sorted(outside)), floating_weights=len(weights)-len(dynamic))


# Text-only Muse RTN review. Checkpoint, ModelSlim description and loader
# module names are different domains. Shared normalization has two calls.
_MUSE = {
    'self_attn.qkv_proj': ('QKVParallelLinear', ['q_proj','k_proj','v_proj'],
                           ['qk_norm.query','qk_norm.key','attention.value']),
    'self_attn.o_proj': ('RowParallelLinear', ['o_proj'], ['post_attention_layernorm']),
    'self_attn.output_gate_proj': ('ColumnParallelLinear', ['gate_proj'], ['sigmoid']),
    'mlp.gate_up_proj': ('MergedColumnParallelLinear', ['gate_proj','up_proj'],
                         ['SiluAndMul.gate','SiluAndMul.up']),
    'mlp.down_proj': ('RowParallelLinear', ['down_proj'], ['post_feedforward_layernorm']),
}


def review_muse(review, folder, tp):
    """Reconcile a static review against the original dense RTN checkpoint.

    The resulting axes can be checked independently of expert ownership.
    This does not register a model, issue a permit or infer QSA readers.
    """
    from fault_injection.b3.service_projection_plan import branch_axes
    spec, digest = read(review)
    info, data, _ = inventory(folder)
    cfg, text, quant, index = (data[key] for key in ('config','text','quant','weight_map'))
    check(spec.get('purpose')=='static_review_only' and spec.get('executable') is False
          and spec.get('qsa_shared_scale_inferred') is False
          and spec.get('model_root_candidate')=='model.layers', 'MUSE_SCOPE')
    check(cfg.get('model_type')=='muse_glimmer' and text.get('model_type')=='muse_glimmer_text'
          and cfg.get('architectures')==['MuseGlimmerForConditionalGeneration']
          and not any(text.get(k) for k in ('num_experts','n_routed_experts','num_experts_per_tok'))
          and index and not info['index_audit']['unrecognized'], 'MUSE_IDENTITY')
    n, heads, kv = (text[k] for k in ('num_hidden_layers','num_attention_heads','num_key_value_heads'))
    check(all(type(v) is int and v>0 for v in (n,tp,heads,kv)) and heads%tp==0 and (kv%tp==0 or tp%kv==0)
          and heads%kv==0, 'MUSE_PARTITION')
    layers = list(range(n))
    axis, theta = text['layer_types'], text['layer_rope_theta']
    check(len(axis)==len(theta)==n and set(axis)=={'full_attention','sliding_attention'}
          and all(type(v) in (float,int) and v>=0 for v in theta), 'MUSE_AXIS')
    for key, kind, rotate in [('sliding_rope','sliding_attention',True),('global_nope','full_attention',False)]:
        expected = [i for i in layers if axis[i]==kind]
        check(spec[key]==expected==[i for i in layers if bool(theta[i])==rotate]
              and all(type(i) is int for i in spec[key]), 'MUSE_AXIS')
    templates = spec['layer_templates']
    check(len(templates)==len(_MUSE) and {t['runtime_suffix'] for t in templates}==set(_MUSE),
          'MUSE_TEMPLATES')
    groups, families, declared, mapping = [], [], set(), {}
    fmt = 'W8A8_DYNAMIC'
    for template in templates:
        suffix = template['runtime_suffix']
        op, components, readers = _MUSE[suffix]
        check(op==template['operator'] and components==template['checkpoint_components'], 'MUSE_COMPONENTS')
        parent = suffix.split('.')[0]
        roles = [parent+'.'+name for name in components]
        groups.append(dict(adapter=suffix, roles=roles, formats=[fmt]))
        for role, reader in zip(roles,readers,strict=True):
            families.append(dict(role=role, layers=layers, format=fmt, readers=[reader]))
            for layer in layers:
                base = f'language_model.layers.{layer}.'
                # ModelSlim describes MLP gate and up together, but stores
                # separate tensor triples. The attention gate stays independent.
                label = base + (suffix if op=='MergedColumnParallelLinear' else role) + '.weight'
                check(quant.get(label)==fmt, 'MUSE_FORMAT '+label)
                declared.add(label)
                for field in ('weight','weight_scale','weight_offset'):
                    key = 'model.' + base + role + '.' + field
                    check(key in index and key not in mapping, 'MUSE_COMPONENT '+key)
                    mapping[key] = (index[key], label, f'model.layers.{layer}.{suffix}', reader)
    axes = branch_axes(dict(geometry=dict(num_hidden_layers=n), families=families, binding_groups=groups))
    logical, modules = sum(map(len,axes.values())), len(axes)*n
    check(spec['logical_projections']==logical and spec['module_sites']==modules, 'MUSE_TOTALS')
    check(declared=={k for k,v in quant.items() if v!='FLOAT'}, 'MUSE_UNCLASSIFIED_FORMAT')
    outside = {k for k in index.keys()-mapping.keys() if k.startswith('model.language_model.layers.')}
    norms = {f'model.language_model.layers.{i}.{name}.weight' for i in layers
             for name in ('input_layernorm','post_attention_layernorm',
                          'pre_feedforward_layernorm','post_feedforward_layernorm')}
    check(outside==norms and all(quant.get(k.removeprefix('model.'))=='FLOAT' for k in norms),
          'MUSE_UNCLASSIFIED_INDEX')
    return dict(purpose='static_review_only', review_sha256=digest, metadata=info['raw_sha256'],
                axis_sha256=signature([axis,theta]), logical_projections=logical, module_candidates=modules,
                layers=n, rope=len(spec['sliding_rope']), nope=len(spec['global_nope']),
                tp=tp, local_q_heads=heads//tp, local_kv_heads=max(1,kv//tp),
                kv_replication=max(1,tp//kv), kv_groups=[list(range(i,i+max(1,tp//kv)))
                for i in range(0,tp,max(1,tp//kv))],
                quant_labels=len(declared), indexed_fields=len(mapping), map_sha256=signature(mapping),
                role_readers={f['role']:f['readers'] for f in families}, paths=groups,
                effective_quantized_sites=None, executable=False, devices_used=False,
                qualification_granted=False)


def reviewed_model(profile, folder):
    """Compile just one audited metadata set. Never substitute the other profile."""
    from fault_injection.b3.service_projection_plan import reviewed_groups
    groups=reviewed_groups(profile)
    spec=compile_model(profile,folder)
    if profile=='q4':
        spec['producer_binding']=producer_binding(profile)
    spec['binding_groups']=groups
    return spec


def generate(q4, v41, *, development_dummy=None):
    names = service_public_names()
    public = {v['internal_name']:k for k,v in names.items()}
    rows = contract_rows()
    check(all(names[public[r['name']]]['source_rows']==[r['row']] for r in rows), 'PUBLIC_MAP')
    result=dict(version=1, purpose='binding_inventory', executable=False,
                contracts=[dict(r,public=public[r['name']]) for r in rows],
                models={m:reviewed_model(m,root) for m,root in (('q4',q4),('v41',v41))})
    if development_dummy is not None:
        result['development']={'v41_dummy':compile_model('v41',development_dummy,development_dummy=True)}
    return result


def _write(output, payload):
    if output.exists():
        check(output.read_bytes()==payload, 'MANIFEST_DRIFT')
    else:
        with output.open('xb') as f:
            f.write(payload)
    print(sha256(payload).hexdigest())


def _model_command(argv):
    parser = argparse.ArgumentParser(description='Single-model inventory only. No runner or write grant.',allow_abbrev=False)
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export-model', help='Export one profile from the installed product.')
    export.add_argument('--profile', required=True)
    export.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('check-model', allow_abbrev=False, help='Verify an external profile against an independent review.')
    verify.add_argument('--profile', required=True)
    verify.add_argument('--input', type=Path, required=True)
    verify.add_argument('--expected-sha256', required=True, help='SHA-256 from the approved review.')
    verify.add_argument('--metadata',type=Path,help='Reconcile this reviewed projection map with local metadata only.')
    verify.add_argument('--wheel',type=Path,help='Check a specific installed candidate and both built-in resources.')
    verify.add_argument('--expected-wheel-sha256',help='Independent candidate digest, required with --wheel.')
    muse = commands.add_parser('review-muse', allow_abbrev=False, help='Text-only RTN metadata. No runtime declaration.')
    muse.add_argument('--review',type=Path,required=True)
    muse.add_argument('--metadata',type=Path,required=True)
    muse.add_argument('--tp',type=int,required=True)
    args = parser.parse_args(argv)
    if args.command=='review-muse':
        print(json.dumps(review_muse(args.review,args.metadata,args.tp),sort_keys=True))
        return
    # Historical wheels can still run the original two-model compiler.
    from fault_injection.b3 import service_model_manifest
    if args.command=='export-model':
        document = service_model_manifest.builtin(args.profile)
        _write(args.output, service_model_manifest.encode(document))
    else:
        selection = service_model_manifest.load_external(
            args.input, expected_sha256=args.expected_sha256, profile=args.profile)
        receipt=dict(profile=selection.profile, sha256=selection.digest, release=selection.reference(),
                     devices_used=False, qualification_granted=False)
        if args.metadata is not None:
            actual=reviewed_model(selection.profile,args.metadata)
            check(service_model_manifest.encode(actual)==service_model_manifest.encode(
                selection.document['projection']),'MODEL_METADATA_DRIFT')
            receipt['metadata']=actual['metadata']
        check((args.wheel is None)==(args.expected_wheel_sha256 is None),'WHEEL_OPTIONS')
        if args.wheel is not None:
            from io import BytesIO
            from zipfile import ZipFile
            from .paired_scope import selected_map
            payload=args.wheel.read_bytes()
            check(sha256(payload).hexdigest()==args.expected_wheel_sha256,'CANDIDATE_DIGEST')
            with ZipFile(BytesIO(payload)) as candidate:
                receipt['inventory']=selected_map(candidate,selection)
            receipt['wheel']=args.expected_wheel_sha256
        print(json.dumps(receipt, sort_keys=True))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ('export-model','check-model','review-muse'):
        return _model_command(argv)
    parser = argparse.ArgumentParser(epilog='Single-model commands: export-model --help, check-model --help, review-muse --help.')
    for key in ('q4','v41','output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--development-dummy', type=Path)
    args = parser.parse_args(argv)
    plan = generate(args.q4,args.v41,development_dummy=args.development_dummy)
    payload = (json.dumps(plan,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()
    _write(args.output, payload)


if __name__ == '__main__':
    main()
