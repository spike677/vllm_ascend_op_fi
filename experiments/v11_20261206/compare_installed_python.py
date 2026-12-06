"""T8 offline comparison: package directory read only, UTF-8 byte path order."""
import argparse,hashlib,json,pathlib

def filtered_manifest_digest(data,package):
    """Drop only the reported generated entries; preserve every retained byte."""
    prefix=b'vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/dynamic/'
    metadata={b'vllm/_version.py'} if package=='vllm' else {b'vllm_ascend/_build_info.py',b'vllm_ascend/_version.py'}
    kept=[];removed=[];seen=set()
    for line in data.splitlines(keepends=True):
        digest,path=line.rstrip(b'\r\n').split(b'  ',1)
        if len(digest)!=64 or path in seen:raise ValueError('INVALID_INSTALL_MANIFEST')
        seen.add(path)
        if path in metadata or (package=='vllm_ascend' and path.startswith(prefix) and path.endswith(b'.py')):removed.append(path)
        else:kept.append(line)
    expected_count=1 if package=='vllm' else 54
    if len(removed)!=expected_count or not metadata<=set(removed):raise ValueError('GENERATED_FILE_SET_UNEXPECTED')
    return dict(package=package,remaining_lines=len(kept),sha256=hashlib.sha256(b''.join(kept)).hexdigest(),removed=[p.decode() for p in removed])
def compare(root,package,manifest):
 expected={}
 for line in manifest.read_text(encoding='utf-8').splitlines():
  sha,path=line.split('  ',1)
  if len(sha)!=64 or path in expected:raise ValueError('INVALID_PUBLIC_MANIFEST')
  expected[path]=sha
 actual={}
 for p in root.rglob('*.py'):
  if '__pycache__' in p.parts:continue
  actual[package+'/'+p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
 rows=[]
 for path in sorted(set(actual)|set(expected),key=lambda p:p.encode()):
  a,b=actual.get(path),expected.get(path)
  if a!=b:rows.append(dict(path=path,status='INSTALL_ONLY' if b is None else 'PUBLIC_ONLY' if a is None else 'DIFFERENT',installed_sha256=a,public_sha256=b))
 return dict(installed_count=len(actual),public_count=len(expected),differences=rows,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--package',choices=['vllm','vllm_ascend'],required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 result=compare(pathlib.Path(a.root),a.package,pathlib.Path(a.manifest));pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
 for r in result['differences']:print(' | '.join(str(r[k] or '-') for k in ('status','path','installed_sha256','public_sha256')))
 print('TOTAL',len(result['differences']))
