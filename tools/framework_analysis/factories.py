"""Bounded return/cached-callable summaries; model functions are never run."""
import ast
from p3_static_registry import walk_statements


def returns(source, symbol, seen=(), depth=8):
    resolved = source.resolve(symbol)
    if resolved['status'] != 'RESOLVED_SOURCE' or resolved.get('kind') not in ('FunctionDef', 'AsyncFunctionDef'):
        return dict(symbol=symbol, candidates=[], unresolved=['FUNCTION_SOURCE_UNRESOLVED'])
    canonical = resolved['symbol']
    if canonical in seen or depth <= 0:
        return dict(symbol=canonical, candidates=[], unresolved=['FACTORY_CYCLE_OR_DEPTH_LIMIT'])
    function = source.node(resolved)
    module = resolved['module']
    bindings = {}
    candidates = []
    gaps = []
    parameters={a.arg for a in (*function.args.posonlyargs,*function.args.args,*function.args.kwonlyargs)}

    def expression(value, conditions, trail=()):
        if isinstance(value, ast.IfExp):
            return (expression(value.body, conditions + [ast.unparse(value.test)], trail)
                    + expression(value.orelse, conditions + ['not (' + ast.unparse(value.test) + ')'], trail))
        if isinstance(value, ast.Name) and value.id in bindings:
            if value.id in trail:
                gaps.append('LOCAL_ALIAS_CYCLE')
                return []
            return [r for node, guards in bindings[value.id]
                    for r in expression(node, conditions + guards, trail + (value.id,))]
        if isinstance(value, (ast.Name, ast.Attribute, ast.Call)):
            expression_node = value.func if isinstance(value, ast.Call) else value
            if ast.unparse(expression_node).partition('.')[0] in parameters:
                gaps.append('FACTORY_PARAMETER_BINDING_REQUIRED:' + ast.unparse(value))
                return []
            rows = []
            for choice in source.expand(module, ast.unparse(expression_node)):
                target = source.resolve(choice['symbol'])
                guards = conditions + choice['conditions']
                if target['status'] != 'RESOLVED_SOURCE':
                    gaps.append('RETURN_EXPRESSION_UNRESOLVED:' + ast.unparse(value))
                elif target.get('kind') == 'ClassDef':
                    rows.append(dict(resolution=target, conditions=guards,
                        result_kind='INSTANCE_CANDIDATE' if isinstance(value, ast.Call) else 'CLASS_VALUE',
                        return_expression=ast.unparse(value), call_arguments_unbound=isinstance(value, ast.Call)))
                elif target.get('kind') in ('FunctionDef', 'AsyncFunctionDef'):
                    if isinstance(value, ast.Call):
                        inner = returns(source, target['symbol'], seen + (canonical,), depth - 1)
                        rows.extend(dict(r, conditions=guards + r['conditions'],
                                         factory_chain=[canonical, *r.get('factory_chain', [])]) for r in inner['candidates'])
                        gaps.extend(inner['unresolved'])
                    else:
                        rows.append(dict(resolution=target, conditions=guards,
                                         result_kind='CALLABLE_VALUE', return_expression=ast.unparse(value)))
            return rows
        gaps.append('RETURN_EXPRESSION_UNRESOLVED:' + ast.unparse(value))
        return []

    for stmt, conditions, scope in walk_statements(function.body):
        if scope:
            continue
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, ast.AnnAssign) else []
        for target in targets:
            if isinstance(target, ast.Name) and stmt.value is not None:
                entry = (stmt.value, list(conditions))
                bindings[target.id] = bindings.get(target.id, []) + [entry] if conditions else [entry]
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            for candidate in expression(stmt.value, list(conditions)):
                candidates.append(dict(candidate, source=dict(path=resolved['path'], sha256=resolved['sha256'], line=stmt.lineno),
                                       factory_chain=candidate.get('factory_chain', [canonical])))
    return dict(symbol=canonical, candidates=candidates, unresolved=sorted(set(gaps)),
                activation_proven=False, parameters_bound=False)
