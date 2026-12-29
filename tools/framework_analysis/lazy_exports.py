"""Interpret a small literal-only lazy export grammar, without importing code."""
import ast
from importlib.util import resolve_name


def target(tree, module, name):
    imports=[n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module=='importlib' and not n.level
             for alias in n.names if alias.name=='import_module' and alias.asname in (None,'import_module')]
    if len(imports)!=1:return None
    # These identifiers must still denote the supported importlib/builtin APIs.
    for stmt in tree.body:
        if isinstance(stmt,(ast.Assign,ast.AnnAssign)):
            targets=stmt.targets if isinstance(stmt,ast.Assign) else [stmt.target]
            if any(isinstance(n,ast.Name) and n.id in ('import_module','getattr') for n in targets):return None
        if isinstance(stmt,(ast.FunctionDef,ast.ClassDef)) and stmt.name in ('import_module','getattr'):return None
    env={'__name__':module,'name':name}
    for stmt in tree.body:
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
            try:env[stmt.targets[0].id]=ast.literal_eval(stmt.value)
            except (ValueError,TypeError):pass
    getters=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='__getattr__']
    if len(getters)!=1 or len(getters[0].args.args)!=1:return None
    if any(isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store) and n.id in ('import_module','getattr')
           for n in ast.walk(getters[0])):return None
    env[getters[0].args.args[0].arg]=name

    def value(node):
        if isinstance(node,ast.Constant):return node.value
        if isinstance(node,ast.Name) and node.id in env:return env[node.id]
        if isinstance(node,(ast.Tuple,ast.List)):return [value(n) for n in node.elts]
        if isinstance(node,ast.IfExp):return value(node.body if value(node.test) else node.orelse)
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):return not value(node.operand)
        if isinstance(node,ast.Compare) and len(node.ops)==1:
            left,right=value(node.left),value(node.comparators[0]);op=node.ops[0]
            if isinstance(op,ast.In):return left in right
            if isinstance(op,ast.NotIn):return left not in right
            if isinstance(op,ast.Eq):return left==right
            if isinstance(op,ast.NotEq):return left!=right
        raise ValueError('DYNAMIC_LAZY_EXPORT')

    def statements(nodes):
        for stmt in nodes:
            if isinstance(stmt,ast.If):
                result=statements(stmt.body if value(stmt.test) else stmt.orelse)
                if result is not None:return result
            elif isinstance(stmt,ast.Raise):raise ValueError('LAZY_EXPORT_NOT_ALLOWED')
            elif isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
                env[stmt.targets[0].id]=value(stmt.value)
            elif isinstance(stmt,ast.Return):
                call=stmt.value
                if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='getattr'
                        and len(call.args)==2 and not call.keywords):raise ValueError('DYNAMIC_LAZY_RETURN')
                imp=call.args[0]
                if not (isinstance(imp,ast.Call) and isinstance(imp.func,ast.Name) and imp.func.id=='import_module'
                        and len(imp.args) in (1,2) and not imp.keywords):raise ValueError('DYNAMIC_LAZY_IMPORT')
                imported=value(imp.args[0]);package=value(imp.args[1]) if len(imp.args)==2 else None
                attr=value(call.args[1])
                if not isinstance(imported,str) or not isinstance(attr,str):raise ValueError('LAZY_EXPORT_LITERAL_REQUIRED')
                if imported.startswith('.'):
                    if not isinstance(package,str):raise ValueError('LAZY_EXPORT_PACKAGE_REQUIRED')
                    imported=resolve_name(imported,package)
                return imported+'.'+attr
            elif isinstance(stmt,ast.Expr) and isinstance(stmt.value,ast.Constant):pass
            else:raise ValueError('LAZY_EXPORT_UNSUPPORTED_STATEMENT')
        return None

    try:return statements(getters[0].body)
    except (ValueError,TypeError,KeyError,ImportError):return None
