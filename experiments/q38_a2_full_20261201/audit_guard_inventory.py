"""Read-only conservative guard census for the owner's pre-implementation review."""
import ast,collections,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
class Scan(ast.NodeVisitor):
 def __init__(self,path,text):self.path=path;self.text=text;self.stack=[];self.rows=[]
 def visit_FunctionDef(self,node):
  self.stack.append(node.name);self.generic_visit(node);self.stack.pop()
 visit_AsyncFunctionDef=visit_FunctionDef
 def visit_ClassDef(self,node):
  self.stack.append(node.name);self.generic_visit(node);self.stack.pop()
 def record(self,node,kind):
  expression=ast.get_source_segment(self.text,node) or ast.unparse(node)
  codes=[n.value for n in ast.walk(node) if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value and n.value.upper()==n.value and any(c.isalpha() for c in n.value)]
  category='STATIC_INDEX_ONLY_NOT_RUNTIME_CLASSIFICATION'
  condition='Control and initialization paths are excluded from A/B/C. For proven model-step paths, use the write ledger and actual all-rank standard recovery outcome, never this error string.'
  self.rows.append(dict(path=self.path,line=node.lineno,callable='.'.join(self.stack),kind=kind,codes=codes,proposal=category,required_proof=condition,expression=expression))
 def visit_Raise(self,node):self.record(node,'raise');self.generic_visit(node)
 def visit_Assert(self,node):self.record(node,'assert');self.generic_visit(node)
 def visit_Call(self,node):
  name=node.func.id if isinstance(node.func,ast.Name) else node.func.attr if isinstance(node.func,ast.Attribute) else ''
  if name in ('require','_require','reject_unknown'):self.record(node,'contract_call')
  self.generic_visit(node)
def main():
 scope=json.loads((HERE/'execution-scope-migrated-20261202.json').read_bytes())
 files=sorted({name for row in scope['rows'] for name in row['dependencies'] if name.endswith('.py')})
 rows=[];identities={}
 for name in files:
  b=(ROOT/name).read_bytes();identities[name]=hashlib.sha256(b).hexdigest();s=Scan(name,b.decode('utf-8-sig'));s.visit(ast.parse(b));rows.extend(s.rows)
 result=dict(schema='dcat.guard.static.index.v2',status='SEARCH_INDEX_ONLY',scope='Conservative import closure, including control-only and historical paths; not a claim every site executes in the 49 mechanisms.',candidate_files=len(files),candidate_sites=len(rows),counts=dict(collections.Counter(r['proposal'] for r in rows)),files=identities,guards=rows,source_coverage_limit='Not a runtime recovery classifier. Native/PyTorch failures and unobserved model paths receive no soft-return qualification.')
 (HERE/'guard-review-inventory-20261202.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
 print(json.dumps({k:result[k] for k in ('status','candidate_files','candidate_sites','counts')}))
if __name__=='__main__':main()
