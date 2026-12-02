"""Relocate hashed evidence references, preserving every original byte.

Different services all use /evidence/service-baseline.json. A delivery must not
alias those files. This produces explicit transport views, never new originals
or expanded baselines. Only matching path/SHA references change; measurements,
counts, identities and conclusions are not edited. The ledger records each
replacement, and the original bytes remain available by their original SHA.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(destination, receipt_ref):
    destination = Path(destination).resolve()

    def read(ref):
        path = (destination / ref['path']).resolve()
        if not path.is_relative_to(destination) or path.is_symlink():
            raise ValueError('TRANSPORT_PATH_OUTSIDE_ARCHIVE')
        raw = path.read_bytes()
        if sha(raw) != ref['sha256']:
            raise ValueError('TRANSPORT_SHA_MISMATCH')
        return raw

    receipt = json.loads(read(receipt_ref))
    if receipt.get('schema') != 'dcat.evidence.transport_views.v1' or receipt.get('qualification_granted') is not False:
        raise ValueError('TRANSPORT_IS_NOT_QUALIFICATION')
    by_view = {r['view']['sha256']: r for r in receipt['records']}
    for row in receipt['records']:
        original, view = read(row['original']), read(row['view'])
        restored = json.loads(view)
        for edit in row['reference_edits']:
            target = restored
            for part in edit['pointer'].split('/')[1:] if edit['pointer'] else []:
                part = part.replace('~1', '/').replace('~0', '~')
                target = target[int(part)] if isinstance(target, list) else target[part]
            if {k: target[k] for k in ('path', 'sha256')} != edit['after']:
                raise ValueError('TRANSPORT_EDIT_DOES_NOT_MATCH_VIEW')
            referenced = by_view.get(edit['after']['sha256'])
            if (referenced is None or referenced['view'] != edit['after']
                    or referenced['original']['sha256'] != edit['before']['sha256']):
                raise ValueError('TRANSPORT_REFERENCE_CHAIN_UNPROVEN')
            target.update(edit['before'])
        if restored != json.loads(original) or not row['reference_edits'] and original != view:
            raise ValueError('TRANSPORT_CHANGED_NONREFERENCE_DATA')
    return dict(status='PASSED', records=len(receipt['records']), qualification_granted=False)


def export(source, destination, effect_name):
    source, destination = Path(source), Path(destination)
    manifest = json.loads((source / 'sources.json').read_bytes())
    entries = manifest['files']
    if effect_name not in entries:
        raise ValueError('EFFECT_NOT_IN_TRANSFER_MANIFEST')
    done, active, ledger = {}, set(), []
    destination.mkdir(parents=True, exist_ok=True)

    def put(folder, raw):
        name = folder + '/' + sha(raw) + '.json'
        path = destination / name
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if path.read_bytes() != raw:
                raise ValueError('CONTENT_ADDRESS_COLLISION')
        else:
            with path.open('xb') as stream:
                stream.write(raw)
        return dict(path=name, sha256=sha(raw))

    def visit(name):
        if name in done:
            return done[name]
        if name in active:
            raise ValueError('EVIDENCE_REFERENCE_CYCLE')
        active.add(name)
        entry = entries[name]
        path = source / entry['local']
        if path.resolve().parent != source.resolve() or path.is_symlink():
            raise ValueError('ORIGINAL_OUTSIDE_TRANSFER_DIRECTORY')
        raw = path.read_bytes()
        if len(raw) != entry['bytes'] or sha(raw) != entry['sha256']:
            raise ValueError('ORIGINAL_TRANSFER_SHA_MISMATCH')
        original = put('originals', raw)
        data = json.loads(raw)
        edits = []

        def rewrite(value, pointer=''):
            if isinstance(value, list):
                return [rewrite(item, pointer + '/' + str(i)) for i, item in enumerate(value)]
            if not isinstance(value, dict):
                return value
            result = {k: rewrite(v, pointer + '/' + k.replace('~', '~0').replace('/', '~1'))
                      for k, v in value.items()}
            if isinstance(value.get('path'), str) and isinstance(value.get('sha256'), str):
                target = PurePosixPath(value['path'].replace('\\', '/')).name
                if target in entries:
                    if entries[target]['sha256'] != value['sha256']:
                        raise ValueError('REFERENCE_VS_TRANSFER_SHA_MISMATCH')
                    replacement = visit(target)
                    if any(value[k] != replacement[k] for k in ('path', 'sha256')):
                        edits.append(dict(pointer=pointer,
                                          before={k: value[k] for k in ('path', 'sha256')},
                                          after=replacement))
                        result.update(replacement)
                elif target.startswith(('EFFECT-RAW-', 'service-baseline', 'service-closing')):
                    raise ValueError('REQUIRED_ORIGINAL_NOT_TRANSFERRED')
            return result

        view = rewrite(data)
        # Unchanged baseline/closing originals keep their exact byte identity.
        view_raw = (json.dumps(view, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode() if edits else raw
        ref = put('views', view_raw)
        ledger.append(dict(source_name=name, original=original, view=ref, reference_edits=edits))
        done[name] = ref
        active.remove(name)
        return ref

    result = visit(effect_name)
    receipt = dict(schema='dcat.evidence.transport_views.v1', qualification_granted=False,
                   source_manifest_sha256=sha((source / 'sources.json').read_bytes()),
                   remote=manifest.get('remote'), effect_view=result, records=ledger)
    receipt_raw = (json.dumps(receipt, ensure_ascii=False, indent=2) + '\n').encode()
    receipt_ref = put('transport', receipt_raw)
    proof = verify(destination, receipt_ref)
    return dict(effect_view=result, transport=receipt_ref, records=ledger, verification=proof)
