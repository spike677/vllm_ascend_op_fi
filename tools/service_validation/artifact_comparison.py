"""Read-only comparison of V4.1 metadata. Does not load model code or tensor files."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('target',type=Path,nargs='?')
    parser.add_argument('--reference-facts',type=Path)
    parser.add_argument('--target-facts',type=Path)
    parser.add_argument('--target-manifest',type=Path,help='Pinned file listing with Name and Size')
    args=parser.parse_args()
    if (args.target_facts or args.target_manifest) and not args.target:
        parser.error('Target metadata requires a target directory')
    result=compare(inventory(args.reference,args.reference_facts),
                   inventory(args.target,args.target_facts,manifest=args.target_manifest) if args.target else None)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
