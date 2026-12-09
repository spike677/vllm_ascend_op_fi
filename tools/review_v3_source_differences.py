"""Generate review-only source AST differences; never register contracts."""
import ast,difflib,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fault_injection.b3.source_contracts import describe_source,_canonical
from fault_injection.b3.reviewed_source_contracts import CONTRACTS
FIVE=('gdn.device','gdn.kernel','quant.dynamic','tp.communicator','tp.parallel_state')
def functions(tree):
    result={}
    for n in tree.body:
        if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):result[n.name]=n
        elif isinstance(n,ast.ClassDef):
            for m in n.body:
                if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)):result[n.name+'.'+m.name]=m
    return result

def generate(source,out):
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf8'));out.mkdir(parents=True,exist_ok=True)
    rows={}
    for key in sorted({k.split('/',1)[1] for k in manifest}):
        pair={};fn={};texts={}
        entries=list(CONTRACTS.get(key,[{}])[0].get('description',{}).get('entries',{}))
        for profile in ('026','qwen4'):
            record=manifest[profile+'/'+key];pair[profile]=dict(record)
            if record['status']!='COPIED_VERIFIED':continue
            raw=(source/record['file']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==record['sha256']
            tree=ast.parse(raw);texts[profile]=ast.unparse(tree).splitlines();fn[profile]=functions(tree)
            try:pair[profile]['description']=describe_source(raw,entries) if entries else None
            except ValueError as error:pair[profile]['description_error']=str(error)
        changes={}
        if len(fn)==2:
            for name in sorted(set(fn['026'])|set(fn['qwen4'])):
                a=fn['026'].get(name);b=fn['qwen4'].get(name)
                if a is None or b is None or _canonical(a)!=_canonical(b):
                    changes[name]=dict(status='added' if a is None else 'removed' if b is None else 'changed',
                        old_line=getattr(a,'lineno',None),new_line=getattr(b,'lineno',None))
            diff='\n'.join(difflib.unified_diff(texts['026'],texts['qwen4'],fromfile='026/'+key,tofile='fixed-image/'+key,lineterm='',n=0))+'\n'
            (out/(key+'.ast.diff')).write_text(diff,encoding='utf8')
        rows[key]=dict(review_scope='R1_APPROVAL_REQUIRED' if key in FIVE else 'DIFFERENCE_ONLY',
            originals=pair,changed_functions=changes,contract_registered=False)
    result=dict(schema='v3-source-ast-review.v1',originals_zip_sha256='2cca5bacdb79f72677d9eb66735780f2af0b98d3615dcf5b6c474bbf09123fef',groups=rows,qualification_granted=False)
    (out/'ast-differences.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for key in FIVE:
        row=rows[key];print(key,len(row['changed_functions']),'changed functions')
        for entry in entries_for(key):
            print('ENTRY',entry,row['changed_functions'].get(entry,'AST_IDENTICAL'))
    return result

def entries_for(key):return list(CONTRACTS[key][0]['description']['entries'])
if __name__=='__main__':generate(Path(sys.argv[1]),Path(sys.argv[2]))
