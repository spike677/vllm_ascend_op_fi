"""Explicit function-call slice; no inferred object or tensor semantics."""
import ast
from p3_static_registry import walk_statements


def calls(source, symbol, image_digest):
    resolved=source.resolve(symbol)
    if resolved.get('status')!='RESOLVED_SOURCE' or resolved.get('kind') not in ('FunctionDef','AsyncFunctionDef'):
        raise ValueError('FUNCTION_SLICE_UNRESOLVED:'+symbol)
    node=source.node(resolved);records=[]
    for statement,guards,scope in walk_statements(node.body):
        if scope:continue
        value=getattr(statement,'value',None)
        if not isinstance(value,ast.AST):continue
        for call in sorted((n for n in ast.walk(value) if isinstance(n,ast.Call)),key=lambda n:(n.lineno,n.col_offset,n.end_col_offset)):
            records.append(dict(id=f'function-slice:{symbol}:{call.lineno}:{call.col_offset}:{call.end_lineno}:{call.end_col_offset}',
                method=symbol,callee=ast.unparse(call.func),conditions=list(guards),
                arguments=[ast.unparse(a) for a in call.args],keywords={k.arg or '**':ast.unparse(k.value) for k in call.keywords},
                source=dict(path=resolved['path'],sha256=resolved['sha256'],line=call.lineno),
                execution='STATIC_CALL_SITE_ONLY',resolution='SEMANTIC_JOIN_REQUIRED'))
    if len({r['id'] for r in records})!=len(records):raise ValueError('FUNCTION_SLICE_DUPLICATE')
    return dict(root=symbol,image_digest=image_digest,source_files={resolved['path']:resolved['sha256']},
        classes=[],calls=records,data_flow=[],qualification_granted=False)
