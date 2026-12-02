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
    if kind in ('json_map','json_records'):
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
        if kind=='json_records':
            key_field=selector.get('key_field')
            if not isinstance(key_field,str) or not isinstance(records,list):
                raise ValueError('CLOSURE_JSON_RECORDS_REQUIRED')
            mapped={}
            for row in records:
                if not isinstance(row,dict) or not isinstance(row.get(key_field),str) or row[key_field] in mapped:
                    raise ValueError('CLOSURE_JSON_RECORD_KEY_INVALID')
                mapped[row[key_field]]=row
            records=mapped
        if not isinstance(records, dict) or record_key not in records:
            raise ValueError('CLOSURE_CATALOG_RECORD_MISSING')
        selected = records[record_key]
        container[pointer[-1]] = {'__mechanism_records__': True}
        return digest(document), digest(selected)
    if kind not in ('python_literal_dict','python_string_sequence','python_call_sequence'):
        raise ValueError('CLOSURE_SELECTOR_UNSUPPORTED')
    if raw.startswith(b'\xef\xbb\xbf'):
        raise ValueError('CLOSURE_CATALOG_BOM_UNSUPPORTED')
    tree = ast.parse(raw)
    matches = []
    assignments = {}

    def walk(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope = scope + [node.name]
        if isinstance(node, ast.Assign) and scope == selector.get('scope', []):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == selector.get('name'):
                matches.append(node.value)
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            assignments.setdefault((tuple(scope),node.targets[0].id),[]).append(node.value)
        for child in ast.iter_child_nodes(node):
            walk(child, scope)
    walk(tree, [])
    if len(matches) != 1:
        raise ValueError('CLOSURE_LITERAL_DICT_NOT_UNIQUE')
    value = matches[0]
    shape=None
    if kind=='python_literal_dict':
        if not isinstance(value,ast.Dict):raise ValueError('CLOSURE_LITERAL_DICT_NOT_UNIQUE')
        key_nodes,values=value.keys,value.values
    else:
        def flatten(node):
            if isinstance(node,(ast.Tuple,ast.List,ast.Set)):
                return list(node.elts),type(node).__name__
            if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):
                a,sa=flatten(node.left);b,sb=flatten(node.right)
                return a+b,['add',sa,sb]
            if (isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='frozenset'
                    and len(node.args)==1 and not node.keywords):
                items,inside=flatten(node.args[0]);return items,['frozenset',inside]
            raise ValueError('CLOSURE_SEQUENCE_SYNTAX_UNREVIEWED')
        values,shape=flatten(value)
        if kind=='python_string_sequence':key_nodes=values
        else:
            key_nodes=[]
            for entry in values:
                if (not isinstance(entry,ast.Call) or not isinstance(entry.func,ast.Name)
                        or entry.func.id!=selector.get('record_type') or not entry.args):
                    raise ValueError('CLOSURE_RECORD_CONSTRUCTOR_UNREVIEWED')
                key_nodes.append(entry.args[0])
    allowed_calls=set(selector.get('record_constructors',[]))
    if kind=='python_call_sequence':allowed_calls.add(selector.get('record_type'))
    for entry in values:
        for node in ast.walk(entry):
            if isinstance(node,ast.Call) and (not isinstance(node.func,ast.Name) or node.func.id not in allowed_calls):
                raise ValueError('CLOSURE_RECORD_EXECUTABLE_EXPRESSION')
            if isinstance(node,(ast.Lambda,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp,ast.NamedExpr,ast.Await,ast.Yield)):
                raise ValueError('CLOSURE_RECORD_EXECUTABLE_EXPRESSION')
    keys=[]
    for key in key_nodes:
        if not isinstance(key,ast.Constant) or not isinstance(key.value,str):
            raise ValueError('CLOSURE_COMPUTED_CATALOG_KEY')
        keys.append(key.value)
    if len(keys) != len(set(keys)):
        raise ValueError('CLOSURE_DUPLICATE_CATALOG_KEY')
    if selector.get('match')=='value':
        if kind!='python_literal_dict' or any(not isinstance(v,ast.Constant) or not isinstance(v.value,str) for v in values):
            raise ValueError('CLOSURE_ALIAS_VALUES_MUST_BE_LITERAL')
        selected_rows=sorted((k,v.value) for k,v in zip(keys,values) if v.value==record_key)
        selected=dict(present=bool(selected_rows),aliases=selected_rows)
        found=bool(selected_rows)
    else:
        found=record_key in keys
        selected = (dict(present=True,value=ast.dump(values[keys.index(record_key)],include_attributes=False))
                    if found else dict(present=False))
    if not found and selector.get('allow_absent') is not True:
        raise ValueError('CLOSURE_CATALOG_RECORD_MISSING')
    lines = raw.splitlines(keepends=True)
    excluded=[value]
    for other in selector.get('other_literal_dicts',[]):
        candidates=assignments.get((tuple(other.get('scope',[])),other['name']),[])
        if len(candidates)!=1 or not isinstance(candidates[0],ast.Dict) or candidates[0] is value:
            raise ValueError('CLOSURE_OTHER_RECORD_MAP_UNREVIEWED')
        candidate=candidates[0]
        if any(not isinstance(k,ast.Constant) or not isinstance(k.value,str) for k in candidate.keys):
            raise ValueError('CLOSURE_OTHER_RECORD_MAP_UNREVIEWED')
        if len({k.value for k in candidate.keys}) != len(candidate.keys):
            raise ValueError('CLOSURE_OTHER_RECORD_MAP_DUPLICATE_KEY')
        if any(isinstance(n,(ast.Call,ast.Lambda,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp,ast.NamedExpr,ast.Await,ast.Yield)) for v in candidate.values for n in ast.walk(v)):
            raise ValueError('CLOSURE_OTHER_RECORD_MAP_UNREVIEWED')
        excluded.append(candidate)
    spans=sorted((sum(map(len,lines[:v.lineno-1]))+v.col_offset,
                  sum(map(len,lines[:v.end_lineno-1]))+v.end_col_offset) for v in excluded)
    if any(b>c for (_,b),(c,_) in zip(spans,spans[1:])):
        raise ValueError('CLOSURE_OVERLAPPING_RECORD_MAPS')
    shared=raw
    for start,end in reversed(spans):
        shared=shared[:start]+b'__DCAT_REVIEWED_RECORD_MAP__'+shared[end:]
    common=hashlib.sha256(shared).hexdigest()
    if shape is not None:common=digest(dict(bytes_sha256=common,container_shape=shape))
    return common, digest(selected)


def build(root, mechanism, policy):
    root = Path(root).resolve()
    return build_from_reader(mechanism, policy, lambda name: source(root, name))


def build_from_reader(mechanism, policy, read_bytes):
    """Use the same closure rule for a checkout and trusted installed roots.

    The reader is supplied by deployment code, never by a request or receipt.
    Logical source names stay stable when wheel installation paths differ.
    """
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
            raw = read_bytes(name)
            files.append(dict(path=name, role=role, sha256=hashlib.sha256(raw).hexdigest()))
    catalogs = []
    seen = set()
    for spec in own.get('catalogs', []):
        name = spec['path']
        key = (name, canonical(spec['selector']))
        if key in seen or name in names:
            raise ValueError('CLOSURE_DUPLICATE_CATALOG')
        seen.add(key)
        common, record = record_projection(read_bytes(name), spec['selector'], spec['record_key'])
        catalogs.append(dict(path=name, selector=spec['selector'], record_key=spec['record_key'],
                             shared_sha256=common, record_sha256=record))
    manifest = dict(schema='dcat.mechanism.closure.v1', mechanism=mechanism,
                    files=files, catalogs=sorted(catalogs, key=lambda x: canonical(x)))
    return dict(manifest=manifest, mechanism_closure_sha256=digest(manifest))


class InstalledSources:
    """Explicit package roots and Native files, without sys.path fallback.

    Deployment must supply the actually imported package roots. Every mapped
    file is read again when computing an identity, so later drift is detected.
    This object does not grant authority or infer any installed library path.
    """
    PREFIXES = ('src/demoncat/', 'fault_injection/', 'dcatpfi_tools/',
                'fault39/src/demoncat_fault39/', 'engineering_closure/')

    def __init__(self, package_roots, native_files):
        if set(package_roots) != set(self.PREFIXES):
            raise ValueError('CLOSURE_EXACT_INSTALLED_PACKAGE_ROOTS_REQUIRED')
        self.package_roots = {k: Path(v).resolve() for k, v in package_roots.items()}
        if any(not p.is_dir() for p in self.package_roots.values()):
            raise ValueError('CLOSURE_INSTALLED_PACKAGE_ROOT_MISSING')
        self.native_files = dict(native_files)
        if any(not name.startswith('native/') or len(Path(name).parts) != 2 for name in self.native_files):
            raise ValueError('CLOSURE_NATIVE_LOGICAL_NAME_REQUIRED')

    def __call__(self, name):
        for prefix, root in self.package_roots.items():
            if name.startswith(prefix):
                return source(root, name[len(prefix):])
        if name in self.native_files:
            path = Path(self.native_files[name])
            if not path.is_absolute() or path.is_symlink() or not path.is_file():
                raise ValueError('CLOSURE_EXPLICIT_NATIVE_FILE_REQUIRED')
            raw = path.read_bytes()
            if not raw.startswith(b'\x7fELF'):
                raise ValueError('CLOSURE_NATIVE_ELF_REQUIRED')
            return raw
        raise ValueError('CLOSURE_UNMAPPED_INSTALLED_SOURCE:' + str(name))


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
