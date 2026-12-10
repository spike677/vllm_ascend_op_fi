"""Read installed Python source only; records interfaces, never grants bindings."""
import hashlib,importlib.util,json,re,sys
from pathlib import Path
TERMS=('get_attention_context','collect_layer_backends','format_model_inspection','slot_mapping','block_table','kv_cache','num_hash_layers','GatedDeltaNet','gated_delta','Qwen3Next','Qwen3_5','Qwen3Sparse','Qwen4','forward_oot','quant_method','packed_modules_mapping','Gumbel','gumbel','exponential_')

def inventory():
    packages={};files=[];counts={term:0 for term in TERMS}
    for package in ('vllm','vllm_ascend'):
        spec=importlib.util.find_spec(package)
        if spec is None:packages[package]=dict(present=False);continue
        roots=[Path(x).resolve() for x in spec.submodule_search_locations or []]
        packages[package]=dict(present=True,origin=spec.origin,roots=[str(p) for p in roots])
        for root in roots:
            for path in sorted(root.rglob('*.py')):
                if path.is_symlink():continue
                raw=path.read_bytes();text=raw.decode('utf8',errors='replace');lines=text.splitlines()
                terms=[t for t in TERMS if t in text]
                if not terms:continue
                hits=[]
                for lineno,line in enumerate(lines,1):
                    matching=[t for t in terms if t in line]
                    if matching:
                        for term in matching:counts[term]+=1
                        hits.append(dict(line=lineno,terms=matching,text=line[:1000]))
                files.append(dict(package=package,path=str(path),relative_path=str(path.relative_to(root)),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),hits=hits))
    return dict(schema='p3.installed-interface-index.v1',packages=packages,counts=counts,files=files,scope='installed Python source presence; semantic review and loaded instance evidence still required',qualification_granted=False)

if __name__=='__main__':
    result=inventory();Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(files=len(result['files']),counts=result['counts'])))
