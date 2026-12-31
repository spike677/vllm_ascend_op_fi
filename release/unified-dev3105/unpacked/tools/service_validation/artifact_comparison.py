"""Read-only comparison of model metadata. Does not load model code or tensor files."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


CONFIG = 'config.json'
QUANT = 'quant_model_description.json'
INDEX = 'model.safetensors.index.json'
QUANT_INDEX = 'quant_model_weights.safetensors.index.json'
# AscendParallelEngramEmbedding._checkpoint_index searches in this order per key.
INDEX_ORDER = (QUANT_INDEX, INDEX)
RUNTIME = ('effective_config','parsed_role_fields','model_classes','shards','versions','image','patches',
           'quantization_methods','readers','weight_revision','weight_manifest_sha256')


def strict_object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError('DUPLICATE_METADATA_KEY')
    return data


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def signature(value):
    return sha256(canonical(value)).hexdigest()


def read(path):
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=strict_object)
    if not isinstance(data, dict) or not data:
        raise ValueError('EMPTY_METADATA')
    canonical(data)  # reject non-finite input
    return data, sha256(raw).hexdigest()


def delta(left, right):
    """Compare every key, including arbitrary nested metadata and type changes."""
    added = sorted(right.keys() - left.keys())
    removed = sorted(left.keys() - right.keys())
    changed = sorted(k for k in left.keys() & right.keys() if canonical(left[k]) != canonical(right[k]))
    def summary(keys):
        return dict(count=len(keys), keys_sha256=signature(keys), first=keys[:12])
    return dict(added=summary(added), removed=summary(removed), changed=summary(changed),
                equal=not (added or removed or changed))


def index_inventory(root, source, text, manifest=None):
    """Resolve keys from metadata only. Never open a tensor file or execute model code."""
    keys, origins, details = {}, {}, {}
    unknown = sorted(p.name for p in root.glob('*.index.json') if p.name not in INDEX_ORDER)
    for name in INDEX_ORDER:
        path = root/name
        if not path.is_file():
            continue
        index, source[name] = read(path)
        mapping = index.get('weight_map')
        if not isinstance(mapping, dict) or not mapping or not all(
                key and type(v) is str and v for key,v in mapping.items()):
            raise ValueError('WEIGHT_MAP')
        overlap = 0
        for key, shard in mapping.items():
            if key in keys:
                if keys[key] != shard:
                    raise ValueError('CONFLICTING_WEIGHT_MAP ' + key)
                overlap += 1
                continue
            keys[key], origins[key] = shard, name
        details[name] = dict(keys=len(mapping),selected=len(mapping)-overlap,overlap=overlap,
                             map_sha256=signature(mapping))
    audit = dict(search_order=list(INDEX_ORDER),unrecognized=unknown,indices=details,
                 status='indexed' if keys else ('unknown_index' if unknown else 'no_index'),
                 shards_read=False,repository=None,revision=None,manifest_checked=False)
    if manifest is not None:
        files, source['manifest'] = read(manifest)
        sizes = {}
        if not isinstance(files.get('files'),list) or not files['files']:
            raise ValueError('MANIFEST_FILES')
        for item in files['files']:
            if (not isinstance(item,dict) or type(item.get('Name')) is not str or not item['Name']
                    or type(item.get('Size')) is not int or item['Size']<0 or item['Name'] in sizes):
                raise ValueError('MANIFEST_FILE')
            sizes[item['Name']] = item['Size']
        for k in (CONFIG,QUANT,*details):
            if sizes.get(k)!=(root/k).stat().st_size:
                raise ValueError('MANIFEST_METADATA_MISMATCH '+k)
        shards = set(keys.values())
        missing = sorted(shards - sizes.keys())
        audit.update(manifest_checked=True,repository=files.get('repository'),revision=files.get('revision'),
                     missing_shards=missing,listed_shard_bytes=None if missing or not shards else
                     sum(sizes[k] for k in shards))
    engram = {}
    for layer in text.get('engram_layer_ids') or []:
        key = f'layers.{layer}.engram.embed.weight'
        engram[key] = dict(index=origins.get(key),shard=keys.get(key),found=key in keys)
    audit['engram'] = engram
    return keys or None,audit


def inventory(root, facts=None, *, manifest=None):
    config, a = read(root/CONFIG)
    quant, b = read(root/QUANT)
    text = config.get('text_config', config)
    if not isinstance(text,dict) or not text:
        raise ValueError('TEXT_CONFIG')
    source = {CONFIG:a, QUANT:b}
    idx, index_audit = index_inventory(root,source,text,manifest)
    recipe = root/'quantization_recipe.yaml'
    if recipe.is_file():
        source[recipe.name] = sha256(recipe.read_bytes()).hexdigest()
    record = {}
    if facts is not None:
        proof, source['evidence'] = read(facts)
        full = proof.get('parsed',{}).get('full',{})
        bound = full.get('metadata',proof.get('metadata',{}))
        if not all(bound.get(k)==source[k] for k in (CONFIG,QUANT)):
            raise ValueError('FACTS_METADATA_MISMATCH')
        if any(bound.get(name)!=source.get(name) for name in INDEX_ORDER):
            raise ValueError('FACTS_INDEX_MISMATCH')
        record = {k:proof[k] for k in RUNTIME if k in proof and proof[k] not in (None,'',[],{})}
        if full.get('fields'):
            record['parsed_role_fields']=full['fields']
        if 'effective_config' in record and not isinstance(record['effective_config'],dict):
            raise ValueError('EFFECTIVE_FIELDS')
    methods = Counter(v if type(v) is str and v in ('FLOAT','W8A8_DYNAMIC','W4A8_DYNAMIC')
                      else 'other' for v in quant.values())
    report = dict(raw_sha256=source, index_audit=index_audit,
                  config_sha256=signature(config), quant_sha256=signature(quant),
                  quant_keys=len(quant), methods=dict(methods), layers=text.get('num_hidden_layers'),
                  index_sources=text.get('index_source_layer_ids'), kv_sources=text.get('kv_source_layer_ids'),
                  weight_index=None if idx is None else dict(keys=len(idx),shards=len(set(idx.values())),
                      map_sha256=signature(idx)), facts_sha256={k:signature(v) for k,v in record.items()})
    return report, dict(config=config, text=text, quant=quant, weight_map=idx), record


def compare(reference, target=None):
    before,left,rleft = reference
    result = dict(reference=before, target=None, differences=None,
                  status='TARGET_PENDING', weight_equality_proven=False,
                  actual_routing_proven=False, qualification_granted=False,
                  require_new_target=['baseline','recovery','effects','routing','topk','shared_experts'])
    if target is None:
        return result
    after,right,rright = target
    fields = {name:delta(left[name],right[name]) if left[name] is not None and right[name] is not None
              else None for name in left}
    facts = {key:('pending' if key not in rleft or key not in rright else
                  'same_reported_value' if canonical(rleft[key])==canonical(rright[key]) else 'changed')
             for key in RUNTIME}
    for k in ('effective_config','parsed_role_fields'):
        if facts[k]!='pending':
            fields[k] = delta(rleft[k],rright[k])
    result.update(target=after,differences=fields,facts=facts,status='REVIEW_REQUIRED')
    return result


def linear_candidates(plan):
    """Newly quantized components in the 0.35 comparison, outside R3 bindings."""
    if plan['model'] != 'q4':
        return []
    axis = plan['geometry']['layer_types']
    bound = {f['role'] for f in plan['families']}
    prefix = 'model.language_model.layers.{layer}.'
    return [dict(role=role, checkpoint_prefix=prefix + path, components=names, experts=1,
                 layers=[i for i, kind in enumerate(axis) if selected is None or kind == selected])
            for role, path, names, selected in (
                ('gdn_input', 'linear_attn.', ['in_proj_qkv','in_proj_z'], 'linear_attention'),
                ('shared_gate_up', 'mlp.shared_expert.', ['gate_proj','up_proj'], None),
                ('shared_down', 'mlp.shared_expert.', ['down_proj'], None),
                ('attention_output', 'self_attn.', ['o_proj'], 'full_attention')) if role not in bound]


def _projection_slots(reference, plan, additional=()):
    baseline, left, _ = reference
    pinned = {k:v for k,v in baseline['raw_sha256'].items() if k not in ('manifest','evidence')}
    if pinned != plan['metadata'] or baseline['index_audit']['unrecognized']:
        raise ValueError('PROJECTION_REFERENCE_MISMATCH')
    if not left['weight_map']:
        raise ValueError('PROJECTION_REFERENCE_INDEX')
    # Classify only concrete keys in the pinned release. New names, formats
    # and extra companion fields must remain visible even if counts agree.
    keys = set(left['quant']) | set(left['weight_map']) | set(additional)
    groups = {}
    claimed = set()
    for family in plan['families'] + linear_candidates(plan):
        slots = set()
        for layer in family['layers']:
            for expert in range(family['experts']):
                base = family['checkpoint_prefix'].format(layer=layer, expert=expert)
                for name in family['components']:
                    stem = base + name + '.'
                    for field in ('weight','weight_scale','weight_offset','scale_bias'):
                        key = stem + field
                        if key in keys:
                            slots.add(key)
        if not slots or claimed & slots or family['role'] in groups:
            raise ValueError('PROJECTION_REFERENCE_OVERLAP')
        groups[family['role']] = slots
        claimed.update(slots)
    # Only this top-level namespace is verified on both reference checkpoints.
    # In particular, do not silently defer an unknown decoder or a cache key.
    rest = keys - claimed
    draft = {k for k in rest if k.startswith('mtp.')}
    if groups.keys() & {'mtp','other'} or any(k.startswith('mtp.') for k in claimed):
        raise ValueError('PROJECTION_REFERENCE_OVERLAP')
    groups['mtp'] = draft
    groups['other'] = rest - draft
    return groups


def change_receipt(reference, declaration, receipt):
    """Reconcile reported format changes with all matching keys in the local reference.

    This is a check of a summary, not a substitute for the new quantization
    description, per-key shard index or actual runtime dispatch.
    """
    plan = declaration['projection']
    groups = _projection_slots(reference, plan)
    files = receipt['files']
    old, new = receipt['old'], receipt['new']
    if (old['files'] != plan['metadata'] or old['shards'] != reference[0]['weight_index']['shards']
            or set(new['files']) != set(old['files'])
            or any(files.get(k,{}).get('sha256') != v for k,v in new['files'].items())
            or (old['files'][CONFIG] == new['files'][CONFIG] and receipt['text_config_equal'] is not True)):
        raise ValueError('CHANGE_RECEIPT_IDENTITY')
    links = [k for k,v in files.items() if v['source'].startswith('shared_inode:')]
    previous_shards = set(reference[1]['weight_map'].values())
    if any(not k.endswith('.safetensors') or files[k]['source'].split(':',1)[1] not in previous_shards
           for k in links):
        raise ValueError('CHANGE_RECEIPT_SHARD')
    if (receipt['header_index_match'] is not True or receipt['verified_count'] != len(files)
            or any(type(v['bytes']) is not int or v['bytes'] <= 0 for v in files.values())
            or any(type(v) is not int or v < 0 for v in receipt['dtypes'].values())
            or receipt['tensors'] != sum(receipt['dtypes'].values())
            or new['shards'] != sum(k.endswith('.safetensors') for k in files)
            or receipt['model_bytes'] != sum(v['bytes'] for v in files.values())
            or receipt['reused_bytes'] != sum(files[k]['bytes'] for k in links)):
        raise ValueError('CHANGE_RECEIPT_TOTALS')
    by_pattern = {}
    for role, keys in groups.items():
        for key in keys:
            if key.endswith('.weight') and key in reference[1]['quant']:
                pat = '.'.join('N' if part.isdecimal() else part for part in key.split('.'))
                by_pattern.setdefault(pat,[]).append((role,key))
    changed, seen = {}, set()
    for entry in receipt['changed']:
        matches = by_pattern.get(entry['pattern'],[])
        if (not matches or type(entry['count']) is not int or len(matches) != entry['count']
                or entry['before']==entry['after']
                or type(entry['after']) is not str or not entry['after']):
            raise ValueError('CHANGE_RECEIPT_PATTERN')
        for role, key in matches:
            if key in seen or reference[1]['quant'][key] != entry['before'] or key not in reference[1]['weight_map']:
                raise ValueError('CHANGE_RECEIPT_KEY')
            seen.add(key)
            changed.setdefault(role, {})[key] = entry['after']
    installed = {f['role'] for f in plan['families']}
    return dict(evidence='reported_changes_vs_reference_keys', revision=receipt['revision'],
                target_metadata=new['files'], shared_shards=sorted(links),
                changed_weights=len(seen), changes={
                    role:dict(count=len(rows), formats=dict(Counter(rows.values())),
                              keys_and_formats_sha256=signature(rows), in_reference_plan=role in installed)
                    for role,rows in changed.items()},
                target_keys_independently_checked=False, runtime_reader_verified=False,
                draft_enabled=None, executable=False, qualification_granted=False)


def projection_delta(reference, target, declaration):
    """Report differences against an installed plan. Metadata never proves a live reader."""
    _, left, _ = reference
    candidate, right, _ = target
    plan = declaration['projection']
    groups = _projection_slots(reference, plan, set(right['quant']) | set(right['weight_map'] or {}))
    installed = {f['role'] for f in plan['families']}
    result = {}
    def entries(table, slots):
        return {k:table[k] for k in slots if k in table}

    for role, slots in groups.items():
        details = dict(in_reference_plan=role in installed)
        for field in ('quant','weight_map'):
            before = entries(left[field], slots)
            after = entries(right[field], slots) if right[field] is not None else None
            details[field] = dict(reference=len(before),target=None if after is None else len(after),
                                  difference=None if after is None else delta(before,after))
        for label, source in (('reference',left),('target',right)):
            values = (source['quant'].get(k) for k in slots if k.endswith('.weight')
                      and (k in source['quant'] or (source['weight_map'] and k in source['weight_map'])))
            details[label+'_weights'] = dict(Counter(
                v if type(v) is str else 'unclassified' for v in values))
        result[role] = details
    fields = tuple(plan['geometry'])
    def declared_fields(source):
        cfg = source['text']
        return {k:cfg[k] for k in fields if k in cfg}
    actual = right['config']
    architectures = actual.get('architectures')
    matches = [r for r in declaration['identity'] if type(architectures) is list
               and r['outer']==actual.get('model_type') and r['text']==right['text'].get('model_type')
               and r['architecture'] in architectures]
    return dict(profile=plan['model'],reference_scope=plan['scope'],families=result,
                declared_identity_matches=len(matches),
                geometry=delta(declared_fields(left),declared_fields(right)),
                unrecognized_indices=candidate['index_audit']['unrecognized'],
                target_indexed=bool(right['weight_map']),draft_enabled=None,
                runtime_reader_verified=False,cache_quantization_verified=False,
                source_or_weight_attribution=False,executable=False,qualification_granted=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('target',type=Path,nargs='?')
    parser.add_argument('--reference-facts',type=Path)
    parser.add_argument('--target-facts',type=Path)
    parser.add_argument('--target-manifest',type=Path,help='Pinned file listing with Name and Size')
    parser.add_argument('--projection',choices=('q4','v41'),
                        help='Compare target keys by role against this installed reference (no writes).')
    parser.add_argument('--change-report',type=Path,help='Review a file verification receipt without loading target shards.')
    args=parser.parse_args()
    if (args.target_facts or args.target_manifest) and not args.target:
        parser.error('Target metadata requires a target directory')
    if args.change_report and (not args.projection or args.target):
        parser.error('Provide --projection and the reference only with --change-report')
    if args.projection and not (args.target or args.change_report):
        parser.error('Projection comparison requires a target or change report')
    reference=inventory(args.reference,args.reference_facts)
    target=inventory(args.target,args.target_facts,manifest=args.target_manifest) if args.target else None
    result=compare(reference,target)
    if args.projection:
        from fault_injection.b3.service_model_manifest import builtin
        declaration=builtin(args.projection)
        if args.change_report:
            receipt,digest=read(args.change_report)
            result['change_report']=dict(change_receipt(reference,declaration,receipt), sha256=digest)
        else:
            result['projection_delta']=projection_delta(reference,target,declaration)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
