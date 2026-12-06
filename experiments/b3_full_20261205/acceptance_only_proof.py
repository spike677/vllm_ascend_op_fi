"""Structural daily-path proof plus exact bytes against the frozen c22 tree."""
import ast,hashlib,json,pathlib,subprocess,sys

BASE='fcab96a0413c7250b45d8c85bc9a0907b138ae4a'


class Daily(ast.NodeTransformer):
    def visit_If(self,node):
        test=ast.unparse(node.test)
        if test in ("self.acceptance_trace is not None", "getattr(self.r, 'acceptance_trace', None) is not None", "getattr(r, 'acceptance_trace', None) is not None", "getattr(runtime, 'acceptance_trace', None) is not None", "event is not None", "trace is not None"):
            if node.orelse:raise ValueError('UNREVIEWED_ACCEPTANCE_ELSE')
            return None
        return self.generic_visit(node)

    def visit_Assign(self,node):
        if ast.unparse(node)=='event = None':return None
        return self.generic_visit(node)


def function(raw,klass,method):
    tree=ast.parse(raw)
    node=next(c for c in tree.body if isinstance(c,ast.ClassDef) and c.name==klass) if klass else tree
    node=next(m for m in node.body if isinstance(m,ast.FunctionDef) and m.name==method)
    if not klass and method=='reduce':
        assignments=[n for n in ast.walk(node) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='trace' for t in n.targets)]
        if len(assignments)!=1 or ast.unparse(assignments[0].value)!="getattr(r, 'acceptance_trace', None)":raise ValueError('COMM_TRACE_GUARD_CHANGED')
    if not klass and method=='call':
        # Only an already-computed scalar is passed into an acceptance helper
        # whose first statement returns before reading it in daily mode.
        calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and ast.unparse(n.func)=='misdirect_trace.prepare']
        if len(calls)!=1:raise ValueError('MISDIRECT_TRACE_CALL_COUNT')
        if calls[0].keywords:
            if len(calls[0].keywords)!=1 or calls[0].keywords[0].arg!='valid' or ast.unparse(calls[0].keywords[0].value)!='valid':raise ValueError('MISDIRECT_DAILY_ARGUMENT_CHANGED')
            calls[0].keywords=[]
    if klass=='Runtime' and method=='replace':
        # A nested reference closure is passed only to _trace_replacement;
        # its first statement returns immediately in daily mode. Verify the
        # closure cannot be called elsewhere before omitting its deferred body.
        references=[n for n in ast.walk(node) if isinstance(n,ast.FunctionDef) and n.name=='reference']
        if len(references)!=1:raise ValueError('REFERENCE_CLOSURE_COUNT')
        uses=[n for n in ast.walk(node) if isinstance(n,ast.Name) and n.id=='reference']
        calls=[n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='_trace_replacement']
        if len(uses)!=1 or len(calls)!=1 or calls[0].args[-1] is not uses[0]:raise ValueError('REFERENCE_CLOSURE_ESCAPED')
        guard=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Runtime')
        guard=next(n for n in guard.body if isinstance(n,ast.FunctionDef) and n.name=='_trace_replacement')
        if ast.unparse(guard.body[0])!='if self.acceptance_trace is None:\n    return replacement':raise ValueError('DAILY_REFERENCE_GUARD')
        references[0].body=[ast.Pass()]
    return ast.dump(ast.fix_missing_locations(Daily().visit(node)),include_attributes=False)


def prove(root,manifest):
    root=pathlib.Path(root);manifest=json.loads(pathlib.Path(manifest).read_bytes())
    records=[]
    for name,old in manifest.items():
        p=root/name;actual=hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        records.append(dict(path=name,c22_sha256=old,candidate_sha256=actual,unchanged=old==actual))
    checks=[]
    trace_tree=ast.parse((root/'fault_injection/b3/misdirect_trace.py').read_bytes())
    prepare=next(n for n in trace_tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
    enabled=next(n for n in trace_tree.body if isinstance(n,ast.FunctionDef) and n.name=='enabled')
    if ast.unparse(prepare.body[0])!='if not enabled(r):\n    return ([], True)' or ast.unparse(enabled.body[0])!="return getattr(r, 'acceptance_trace', None) is not None":raise ValueError('MISDIRECT_DAILY_GUARD_CHANGED')
    for path,klass,method in (
        ('fault_injection/b3/runtime.py','Runtime','_install_kv_dispatchers'),
        ('fault_injection/b3/runtime.py','Runtime','replace'),
        ('fault_injection/b3/quant.py','QuantMode','__torch_dispatch__'),
        ('fault_injection/b3/vision.py','VisionMode','__torch_dispatch__'),
        ('fault_injection/b3/row26.py','ResidualMode','__torch_dispatch__'),
        ('fault_injection/b3/matmul.py','HeadMode','__torch_dispatch__'),
        ('fault_injection/b3/communication.py',None,'reduce'),
        ('fault_injection/b3/kv_misdirect.py',None,'call'),
        ('fault_injection/b3/weights.py',None,'activate')):
        old=subprocess.check_output(['git','show',BASE+':'+path],cwd=root)
        if hashlib.sha256(old).hexdigest()!=manifest[path]:raise ValueError('C22_GIT_BASE_MISMATCH:'+path)
        a,b=function(old,klass,method),function((root/path).read_bytes(),klass,method)
        if a!=b:raise ValueError('DAILY_AST_CHANGED:'+path)
        checks.append(dict(path=path,method=(klass+'.' if klass else '')+method,daily_ast_equal=True,
                           ast_sha256=hashlib.sha256(a.encode()).hexdigest()))
    unchanged={r['path'] for r in records if r['unchanged']}
    protected=['fault_injection/b3/'+n for n in ('native.py','storage.py','slot_ledger.py','primitives.py','catalogue.py','recipes.py','generic.py') if 'fault_injection/b3/'+n in manifest]
    if not set(protected)<=unchanged:raise ValueError('PROTECTED_DAILY_MECHANISM_CHANGED')
    return dict(scope='draft structural check; A2 full-logits equivalence still required',baseline=BASE,
                file_comparison=records,daily_functions=checks,protected_files=protected,npu_equivalence_proven=False,
                changed_files=[r['path'] for r in records if not r['unchanged']])


if __name__=='__main__':
    result=prove(sys.argv[1],sys.argv[2]);pathlib.Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(daily_ast_equal=True,unchanged=sum(r['unchanged'] for r in result['file_comparison']),changed=result['changed_files'])))
