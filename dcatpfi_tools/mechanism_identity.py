"""Mechanism execution identity, independent of release archive provenance.

Policies are reviewed build inputs, never supplied through a user request.
This module computes identities; it does not grant admission or qualification.
"""
import ast
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False, allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source(root, name):
    if (not isinstance(name, str) or '\\' in name or ':' in name
            or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts):
        raise ValueError('CLOSURE_PATH_INVALID')
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('CLOSURE_MEMBER_MISSING_OR_OUTSIDE_ROOT:' + name)
    return path.read_bytes()


def record_projection(raw, selector, record_key):
    """Split explicitly named literal metadata from its shared parsing context.

    Python projection supports only one literal dict assignment in a precisely
    named lexical scope. All bytes outside that dict stay in the shared hash.
    Unknown/computed keys, duplicate keys and ambiguous targets are rejected.
    """
    kind = selector.get('kind')
    if kind == 'json_map':
        def unique(pairs):
            result={}
            for key,value in pairs:
                if key in result:raise ValueError('CLOSURE_DUPLICATE_JSON_KEY')
                result[key]=value
            return result
        document = json.loads(raw, object_pairs_hook=unique)
        container = document
        pointer = selector.get('path')
        if not isinstance(pointer, list) or not pointer or not all(isinstance(x, str) for x in pointer):
            raise ValueError('CLOSURE_JSON_POINTER_REQUIRED')
        for part in pointer[:-1]:
            container = container[part]
        records = container[pointer[-1]]
        if not isinstance(records, dict) or record_key not in records:
            raise ValueError('CLOSURE_CATALOG_RECORD_MISSING')
        selected = records[record_key]
        container[pointer[-1]] = {'__mechanism_records__': True}
        return digest(document), digest(selected)
    if kind != 'python_literal_dict':
        raise ValueError('CLOSURE_SELECTOR_UNSUPPORTED')
    if raw.startswith(b'\xef\xbb\xbf'):
        raise ValueError('CLOSURE_CATALOG_BOM_UNSUPPORTED')
    tree = ast.parse(raw)
    matches = []

    def walk(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + [node.name]
        if isinstance(node, ast.Assign) and scope == selector.get('scope', []):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == selector.get('name'):
                matches.append(node.value)
        for child in ast.iter_child_nodes(node):
            walk(child, scope)
    walk(tree, [])
    if len(matches) != 1 or not isinstance(matches[0], ast.Dict):
        raise ValueError('CLOSURE_LITERAL_DICT_NOT_UNIQUE')
    value = matches[0]
    keys = []
    for key in value.keys:
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            raise ValueError('CLOSURE_COMPUTED_CATALOG_KEY')
        keys.append(key.value)
    if len(keys) != len(set(keys)):
        raise ValueError('CLOSURE_DUPLICATE_CATALOG_KEY')
    if record_key not in keys:
        raise ValueError('CLOSURE_CATALOG_RECORD_MISSING')
    selected = ast.dump(value.values[keys.index(record_key)], include_attributes=False)
    lines = raw.splitlines(keepends=True)
    start = sum(map(len, lines[:value.lineno - 1])) + value.col_offset
    end = sum(map(len, lines[:value.end_lineno - 1])) + value.end_col_offset
    shared = raw[:start] + b'__DCAT_REVIEWED_RECORD_MAP__' + raw[end:]
    return hashlib.sha256(shared).hexdigest(), digest(selected)


def build(root, mechanism, policy):
    root = Path(root).resolve()
    if policy.get('schema') != 'dcat.closure.policy.v1':
        raise ValueError('CLOSURE_POLICY_SCHEMA')
    entries = policy.get('mechanisms', {})
    if mechanism not in entries:
        raise ValueError('CLOSURE_MECHANISM_UNKNOWN')
    own = entries[mechanism]
    shared = policy.get('shared_files')
    private = own.get('private_files', [])
    if not isinstance(shared, list) or not shared or not isinstance(private, list):
        raise ValueError('CLOSURE_SHARED_FILES_REQUIRED')
    names = shared + private
    if len(names) != len(set(names)):
        raise ValueError('CLOSURE_DUPLICATE_MEMBER')
    files = []
    for role, members in (('shared', shared), ('private', private)):
        for name in sorted(members):
            raw = source(root, name)
            files.append(dict(path=name, role=role, sha256=hashlib.sha256(raw).hexdigest()))
    catalogs = []
    seen = set()
    for spec in own.get('catalogs', []):
        name = spec['path']
        key = (name, canonical(spec['selector']))
        if key in seen or name in names:
            raise ValueError('CLOSURE_DUPLICATE_CATALOG')
        seen.add(key)
        common, record = record_projection(source(root, name), spec['selector'], spec['record_key'])
        catalogs.append(dict(path=name, selector=spec['selector'], record_key=spec['record_key'],
                             shared_sha256=common, record_sha256=record))
    manifest = dict(schema='dcat.mechanism.closure.v1', mechanism=mechanism,
                    files=files, catalogs=sorted(catalogs, key=lambda x: canonical(x)))
    return dict(manifest=manifest, mechanism_closure_sha256=digest(manifest))


def binding_identity(closure, facts, *, mode, variant, parameter_range, release_sha256):
    manifest = closure.get('manifest', {})
    if (manifest.get('schema') != 'dcat.mechanism.closure.v1'
            or digest(manifest) != closure.get('mechanism_closure_sha256')):
        raise ValueError('CLOSURE_MANIFEST_DIGEST_MISMATCH')
    if not isinstance(facts, dict) or not facts:
        raise ValueError('CLOSURE_DEPLOYMENT_FACTS_REQUIRED')
    if not isinstance(release_sha256,str) or re.fullmatch('[0-9a-f]{64}',release_sha256) is None:
        raise ValueError('CLOSURE_RELEASE_PROVENANCE_REQUIRED')
    # Required factual fields are enforced by the existing deployment validator.
    key = dict(mechanism=manifest['mechanism'],
               mechanism_closure_sha256=closure['mechanism_closure_sha256'],
               deployment_facts_sha256=digest(facts), mode=mode, variant=variant,
               parameter_range=parameter_range)
    bound = digest(key)
    return dict(key, schema='dcat.mechanism.binding.v1', deployment_sha256=bound, registration_sha256=bound,
                release_sha256=release_sha256)


def verify_reuse(evidence, current):
    """Current must come from a trusted installed build and observed facts."""
    fields=('mechanism','mechanism_closure_sha256','deployment_facts_sha256','mode','variant','parameter_range')
    for record in (evidence,current):
        if record.get('schema')!='dcat.mechanism.binding.v1' or any(k not in record for k in fields):
            raise ValueError('CLOSURE_BINDING_SCHEMA_OR_FIELDS')
        for key in ('mechanism_closure_sha256','deployment_facts_sha256','release_sha256'):
            if not isinstance(record.get(key),str) or re.fullmatch('[0-9a-f]{64}',record[key]) is None:
                raise ValueError('CLOSURE_BINDING_HASH_REQUIRED:'+key)
        expected=digest({k:record[k] for k in fields})
        if record.get('registration_sha256')!=expected or record.get('deployment_sha256')!=expected:
            raise ValueError('CLOSURE_BINDING_DIGEST_MISMATCH')
    for key in ('mechanism', 'mechanism_closure_sha256', 'deployment_facts_sha256',
                'mode', 'variant', 'parameter_range', 'deployment_sha256', 'registration_sha256'):
        if key not in current or key not in evidence or evidence[key] != current[key]:
            raise ValueError('CLOSURE_EVIDENCE_IDENTITY_MISMATCH:' + key)
    # release_sha256 intentionally remains provenance; never rewrite originals.
    return True
