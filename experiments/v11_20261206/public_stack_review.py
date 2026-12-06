"""Reproducible source-only review: no framework import and no admission change."""
import argparse,ast,hashlib,json,pathlib,re

SPECS={
 'attention.backend':('vllm_ascend/attention/attention_v1.py',['AscendAttentionBackendImpl.forward','AscendAttentionBackendImpl.forward_impl']),
 'rope.attention':('vllm_ascend/patch/worker/patch_qwen3_5.py',['AscendQwen3NextAttention.forward']),
 'rope.kernel':('vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py',['triton_split_qkv_rmsnorm_mrope']),
 'quant.dynamic':('vllm_ascend/quantization/methods/w8a8_dynamic.py',['AscendW8A8DynamicLinearMethod.apply','AscendW8A8DynamicLinearMethod.process_weights_after_loading']),
 'native.decoder':('vllm/model_executor/models/qwen3_next.py',['Qwen3NextDecoderLayer.forward']),
 'native.norm':('vllm_ascend/ops/layernorm.py',['AscendRMSNorm.forward_oot','AscendGemmaRMSNorm.forward_oot']),
 'sampling.exponential':('vllm_ascend/sample/sampler.py',['random_sample']),
 'gdn.device':('vllm_ascend/device/device_op.py',['DeviceOperator.fused_gdn_gating']),
 'gdn.kernel':('vllm_ascend/ops/triton/fused_gdn_gating.py',['fused_gdn_gating_patch']),
 'tp.parallel_state':('vllm/distributed/parallel_state.py',['GroupCoordinator.all_reduce','get_tp_group']),
 'tp.communicator':('vllm/distributed/device_communicators/base_device_communicator.py',['DeviceCommunicatorBase.all_reduce']),
 'runner.actual_binding':('vllm_ascend/worker/model_runner_v1.py',['NPUModelRunner.execute_model','NPUModelRunner.sample_tokens','NPUModelRunner._model_forward']),
 'sampler.actual_binding':('vllm/v1/sample/sampler.py',['Sampler.forward','Sampler.sample']),
 'gdn.actual_binding':('vllm_ascend/ops/gdn.py',['AscendGatedDeltaNetAttention.forward']),
}

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest() if p and p.is_file() else None
def functions(path):
 if not path or not path.exists():return {}
 result={}
 def walk(node,prefix=''):
  for child in ast.iter_child_nodes(node):
   if isinstance(child,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
    name=prefix+child.name
    if not isinstance(child,ast.ClassDef):result[name]=child
    walk(child,name+'.')
 walk(ast.parse(path.read_bytes()));return result
def details(node):
 if node is None:return None
 return dict(line=node.lineno,signature=ast.unparse(node.args),
             ast_sha256=hashlib.sha256(ast.dump(node).encode()).hexdigest(),
             calls=sorted({ast.unparse(n.func) for n in ast.walk(node) if isinstance(n,ast.Call)}))
def main(args):
 out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True)
 root=pathlib.Path(args.public);old=pathlib.Path(args.baseline);cache=pathlib.Path(args.cache)
 meta=[];allfiles={}
 for repo in ('vllm','vllm-ascend'):
  m=json.loads((root/(repo+'.json')).read_bytes());lines=[]
  for row in m['files']:
   assert digest(root/repo/row['path'])==row['sha256']
   lines.append(row['sha256']+'  '+row['path']+'\n');allfiles[row['path']]=row['sha256']
  name=repo+'-v0.30.0-python.SHA256SUMS';(out/name).write_bytes(''.join(lines).encode())
  meta.append(dict(repository=repo,commit=m['commit'],tag=m['tag'],count=m['count'],archive_sha256=m['archive_sha256'],manifest=name,manifest_sha256=digest(out/name)))
 raw=pathlib.Path(args.yellow).read_bytes();text=raw.decode('utf-8-sig');t1=text.split('T1 软件包总摘要和重点文件',1)[1].split('T4 Qwen',1)[0]
 t1rows={p:s for p,s in re.findall(r'\| ((?:vllm|vllm_ascend)/[^ |]+\.py) \| ([a-f0-9]{64})',t1)}
 t1only=text.split('T1 软件包总摘要和重点文件',1)[1].split('T2 Qwen',1)[0]
 t1paths=set(re.findall(r'\| ((?:vllm|vllm_ascend)/[^ |]+\.py) \| [a-f0-9]{64}',t1only))
 checks=[dict(path=p,source_section='T1' if p in t1paths else 'T3',reported_sha256=s,public_sha256=allfiles.get(p),match=s==allfiles.get(p)) for p,s in sorted(t1rows.items())]
 assert all(r['match'] for r in checks)
 stack=ast.parse(pathlib.Path(args.stack).read_bytes());sources=next(ast.literal_eval(n.value) for n in stack.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SOURCES' for t in n.targets))
 assert set(sources)<=set(SPECS)
 rows=[]
 for key,(path,names) in SPECS.items():
  repo='vllm-ascend' if path.startswith('vllm_ascend/') else 'vllm'
  a=old/path
  if not a.exists():a=cache/(repo+('-v0.26.0rc1' if repo=='vllm-ascend' else '-v0.26.0'))/path
  newpath=path.replace('methods/w8a8_dynamic.py','methods/w8a8/w8a8_dynamic.py');b=root/repo/newpath
  expected=sources.get(key);before=digest(a);after=digest(b)
  if expected:assert before==expected,(key,before,expected)
  aa,bb=functions(a),functions(b);func=[]
  for name in names:
   newname='BaseDeviceAdaptor.fused_gdn_gating' if name=='DeviceOperator.fused_gdn_gating' else name
   oldname=name if name in aa else newname
   x,y=details(aa.get(oldname)),details(bb.get(newname));func.append(dict(name=name,resolved_old_name=oldname,resolved_new_name=newname,before=x,after=y,status='MISSING' if y is None else 'MATCH' if x and x['ast_sha256']==y['ast_sha256'] else 'DRIFT',calls_added=sorted(set((y or {}).get('calls',[]))-set((x or {}).get('calls',[]))),calls_removed=sorted(set((x or {}).get('calls',[]))-set((y or {}).get('calls',[])))))
  rows.append(dict(key=key,path_026=path,path_030=newpath,sha256_026=before,sha256_030=after,hardcoded_sha=expected,status='MISSING' if after is None else 'MATCH' if before==after else 'DRIFT',functions=func,qualification_granted=False))
 result=dict(schema='dcat.public-stack-review.v1',source_profiles=meta,yellow_t0_t7_sha256=hashlib.sha256(raw).hexdigest(),yellow_t1_checks=[v for v in checks if v['source_section']=='T1'],yellow_t3_extra_checks=[v for v in checks if v['source_section']=='T3'],source_entries=rows,qualification_granted=False)
 (out/'public-stack-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 for version in ('026','030'):
  profile=dict(schema='dcat.stack-profile.v1',version=version,origin='rc1 source-pinned + actual a04 container' if version=='026' else 'public immutable commits; T1 subset verified',entries=[dict(key=r['key'],path=r['path_'+version],sha256=r['sha256_'+version],review_status='BASELINE' if version=='026' else r['status']) for r in rows],qualification_granted=False,injection_admission_enabled=False)
  if version=='030':
   profile['public_common_tree_status']='WAIT_FILTERED_INSTALL_MANIFEST_DIGEST'
   profile['expected_common_manifests']=meta
   profile['additional_install_identities']=[dict(kind='generated_version_metadata',paths=['vllm/_version.py','vllm_ascend/_build_info.py','vllm_ascend/_version.py'],sha256=None,status='UNKNOWN'),dict(kind='build_generated_tbe_python',count=52,path_prefix='vllm_ascend/_cann_ops_custom/vendors/custom_transformer/op_impl/ai_core/tbe/custom_transformer_impl/dynamic/',filenames=None,sha256=None,build_provenance=None,status='UNKNOWN',candidate_consumers=['DSA/indexer sparse fusion','MLA/attention fusion','MoE/gating and grouped matmul fusion'],operator_to_generated_file_join='WAIT_FILE_LIST_SHA_AND_BUILD_SOURCE',note='Public callers do not prove which of the 52 generated files they load; torch_npu MC2 dispatch_v2/combine_v2 is not automatically assigned to this class.')]
  (out/('stack-profile-'+version+'.json')).write_text(json.dumps(profile,indent=2)+'\n')
 print(json.dumps(dict(manifests=meta,t1_matches=len(t1paths),t3_extra_matches=len(checks)-len(t1paths),total_matches=len(checks),fixed_entries=len(sources),source_status={s:sum(r['status']==s for r in rows if r['hardcoded_sha']) for s in ('MATCH','DRIFT','MISSING')})))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for name in ('public','baseline','cache','yellow','stack','output'):p.add_argument('--'+name,required=True)
 main(p.parse_args())
