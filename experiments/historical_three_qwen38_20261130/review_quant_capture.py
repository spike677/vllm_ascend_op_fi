"""Review only the captured real DynamicQuant -> QMM chains, retaining window gaps."""
import hashlib,json,pathlib,sys,zipfile
from compare_capture import tensor_stats
p=pathlib.Path(sys.argv[1]);out={'archive_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'scope':'Captured DynamicQuant/QMM statistics only; full-window differences retained; hashes in raw receipts prove model-output recovery.','ranks':[]}
with zipfile.ZipFile(p) as z:
 for rank in (0,1):
  frames=[];maps=[]
  for step in range(3):
   n=next(n for n in z.namelist() if f'/step{step}/' in n and n.endswith(f'/rank{rank}/dump.json'))
   frames.append(json.loads(z.read(n))['data']);maps.append(json.loads(z.read(n.replace('dump.json','construct.json'))))
  indexed=[]
  for data,construct in zip(frames,maps):
   paths={}
   for name in data:
    kind='dq' if name.startswith('NPU.npu_dynamic_quant.') else 'qmm' if name.startswith('NPU.npu_quant_matmul.') else None
    if kind:
     site=construct[name];assert kind not in paths.setdefault(site,{}),'AMBIGUOUS_CHAIN'
     paths[site][kind]=tensor_stats(data[name])
   indexed.append(paths)
  assert indexed[0] and set(indexed[0])==set(indexed[1])==set(indexed[2])
  chains=[]
  for site in indexed[0]:
   b,f,r=[x[site] for x in indexed];assert all(set(x)=={'dq','qmm'} for x in (b,f,r))
   qscale_join=all(x['dq']['output'][0]==x['qmm']['input_args'][0] and x['dq']['output'][1]==x['qmm']['input_kwargs']['pertoken_scale'] for x in (b,f,r))
   scale=f['dq']['output'][1]
   chains.append({'site':site,'input_statistics_equal':b['dq']['input_args']==f['dq']['input_args'],'quantized_output_changed':b['dq']['output']!=f['dq']['output'],'qmm_output_changed':b['qmm']['output']!=f['qmm']['output'],'q_and_scale_consumed':qscale_join,'shared_scale':scale,'scale_uniform':scale['Min']==scale['Max'],'recovery_statistics_exact':b==r})
  b,f,r=frames
  gaps=[{'node':k,'site':maps[0].get(k)} for k in b if k not in r or tensor_stats(b[k])!=tensor_stats(r[k])]
  out['ranks'].append({'rank':rank,'nodes':list(map(len,frames)),'full_window_recovery_differences':gaps,'chains':chains,'target_chain_statistics_passed':all(x['q_and_scale_consumed'] and x['scale_uniform'] and x['recovery_statistics_exact'] for x in chains) and any(x['input_statistics_equal'] and x['quantized_output_changed'] and x['qmm_output_changed'] for x in chains)})
out['target_chain_statistics_passed']=all(x['target_chain_statistics_passed'] for x in out['ranks'])
p.with_suffix('.chains.json').write_text(json.dumps(out,indent=2),encoding='utf-8',newline='\n')
print(json.dumps({**out,'ranks':[{k:v for k,v in x.items() if k not in ('chains','full_window_recovery_differences')} for x in out['ranks']]},indent=2))
