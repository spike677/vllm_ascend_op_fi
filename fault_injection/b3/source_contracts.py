"""Read source contracts without importing or executing the inspected package.

Contracts describe signatures, calls, return expressions, and the complete AST
of the entry's local dependency closure. A matching call set alone never grants
admission. File hashes identify evidence; comments and unrelated definitions do
not require a new hash allowlist. Runtime bindings/layouts are a separate gate.
"""
import ast
import copy
import hashlib
import json
from pathlib import Path


class ContractError(ValueError):
    pass


def _canonical(node):
    node = copy.deepcopy(node)
    for item in ast.walk(node):
        if isinstance(item, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if item.body and isinstance(item.body[0], ast.Expr):
                value = item.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    item.body.pop(0)
    def stable(value):
        if isinstance(value, ast.AST):
            return dict(node=type(value).__name__, fields={field:stable(item)
                for field,item in ast.iter_fields(value)
                if not (field=='type_params' and not item)})
        if isinstance(value, list):return [stable(item) for item in value]
        if isinstance(value, bytes):return {'bytes':value.hex()}
        if isinstance(value, complex):return {'complex':[value.real,value.imag]}
        if value is Ellipsis:return {'ellipsis':True}
        return value
    return json.dumps(stable(node),sort_keys=True,separators=(',',':'),ensure_ascii=True)


def describe_source(raw, entries):
    """Select whole entry classes/functions and all local named dependencies.

    Module imports, assignments, and executable statements are included: a
    constant, alias, decorator, or module-level monkeypatch cannot evade review.
    Whole classes include properties and helper methods, not just named calls.
    """
    try:
        tree = ast.parse(raw)
    except (SyntaxError, UnicodeError, ValueError) as error:
        raise ContractError('SOURCE_PARSE_FAILED') from error
    definitions = {}
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in definitions:
                raise ContractError('DUPLICATE_TOP_LEVEL_DEFINITION:' + node.name)
            definitions[node.name] = node
    selected = {}
    for entry in entries:
        names = entry.split('.')
        if not names or len(names) > 2 or names[0] not in definitions:
            raise ContractError('ENTRY_MISSING:' + entry)
        root = definitions[names[0]]
        candidates = [root] if len(names) == 1 else [n for n in root.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == names[1]]
        if len(candidates) != 1 or not isinstance(candidates[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            raise ContractError('ENTRY_AMBIGUOUS_OR_NOT_FUNCTION:' + entry)
        function = candidates[0]
        signature=(_canonical(function.args) if not isinstance(function,ast.ClassDef) else
                   dict(kind='class',bases=[_canonical(n) for n in function.bases],
                        keywords=[_canonical(n) for n in function.keywords]))
        selected[entry] = dict(signature=signature,
            decorators=[_canonical(n) for n in function.decorator_list],
            calls=sorted({ast.unparse(n.func) for n in ast.walk(function) if isinstance(n, ast.Call)}),
            returns=sorted({_canonical(n.value) if n.value else 'None'
                            for n in ast.walk(function) if isinstance(n, ast.Return)}))
    pending = {n.split('.')[0] for n in entries}
    closure = {}
    def dependencies(node):
        nodes = list(ast.walk(node))
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id in ('globals','locals','eval','exec','__import__') for n in nodes):
            return set(definitions)
        return {n.id for n in nodes if isinstance(n, ast.Name) and n.id in definitions} | {
            n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in definitions}
    # All module-level executable statements are part of the contract as well.
    context = [n for n in tree.body if not isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
    for n in context:
        pending.update(dependencies(n))
    while pending:
        name = pending.pop()
        if name in closure:
            continue
        node = definitions[name]
        closure[name] = hashlib.sha256(_canonical(node).encode()).hexdigest()
        pending.update(dependencies(node) - set(closure))
    context_ast = _canonical(ast.Module(body=context, type_ignores=[]))
    return dict(entries=selected, local_dependencies=dict(sorted(closure.items())),
                module_context=hashlib.sha256(context_ast.encode()).hexdigest())


def check_source_contract(path, contracts):
    """Return a source probe only; never infer qualification or runtime layout."""
    base = dict(qualified=False, admissible=False, runtime_structure_required=True)
    try:
        raw = Path(path).read_bytes()
    except (TypeError, OSError) as error:
        return dict(base, status='UNKNOWN', reason='SOURCE_UNREADABLE', error=type(error).__name__)
    base['actual_sha256'] = hashlib.sha256(raw).hexdigest()
    if not contracts:
        return dict(base, status='UNKNOWN', reason='SOURCE_CONTRACT_NOT_DEFINED')
    mismatches = []
    for contract in contracts:
        try:
            actual = describe_source(raw, tuple(contract['description']['entries']))
        except ContractError as error:
            mismatches.append(dict(contract=contract['id'], reason=str(error)))
            continue
        expected = contract['description']
        differences = [field for field in ('entries', 'local_dependencies', 'module_context')
                       if actual[field] != expected[field]]
        if not differences:
            return dict(base, status='PROBE_PASSED', admissible=True, reason=None,
                        contract=contract['id'], entry_observations=actual['entries'],
                        dependency_names=sorted(actual['local_dependencies']))
        mismatches.append(dict(contract=contract['id'], reason='SOURCE_SEMANTICS_UNREVIEWED',
                               differences=differences, entry_observations=actual['entries']))
    return dict(base, status='UNKNOWN', reason='SOURCE_CONTRACT_NOT_PROVEN', alternatives=mismatches)
