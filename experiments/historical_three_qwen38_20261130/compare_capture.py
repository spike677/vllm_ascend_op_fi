"""Read only ordinary msprobe statistics; never use injected labels to find a diff."""
import json,pathlib,sys,zipfile,hashlib

def tensor_stats(value):
    if isinstance(value,list):return [tensor_stats(v) for v in value]
    if not isinstance(value,dict):return value
    if value.get('type')=='torch.Tensor':
        return {k:value.get(k) for k in ('type','dtype','shape','Max','Min','Mean','Norm')}
    return {k:tensor_stats(v) for k,v in value.items() if k not in ('requires_grad','tensor_id','data_ptr','device','device_index')}

def compare(archive):
    report={'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'ranks':[],
            'scope':'ordinary msprobe statistics, not a complete tensor equality claim'}
    with zipfile.ZipFile(archive) as z:
        for rank in (0,1):
            paths=[n for n in z.namelist() if n.endswith(f'/rank{rank}/dump.json')]
            selected=[]
            for step in range(3):
                candidates=[n for n in paths if f'/step{step}/' in n]
                assert len(candidates)==1,('CAPTURE_STEP_MISSING_OR_AMBIGUOUS',rank,step,candidates)
                data=json.loads(z.read(candidates[0]));assert data['task']=='statistics'
                selected.append(data['data'])
            b,f,r=selected
            keys=[k for k in b if not k.startswith('Module.')]
            assert keys,'NO_API_RECORDS'
            structural=set(b)==set(f)==set(r)
            diffs=[k for k in keys if k in f and tensor_stats(b[k])!=tensor_stats(f[k])]
            recovery=[k for k in b if k not in r or tensor_stats(b[k])!=tensor_stats(r[k])]
            dq=[k for k in keys if 'npu_dynamic_quant' in k]
            qmm=[k for k in keys if 'npu_quant_matmul' in k]
            row={'rank':rank,'nodes':[len(x) for x in selected],'node_set_equal':structural,
                 'first_api_stat_difference':diffs[0] if diffs else None,'differing_api_nodes':len(diffs),
                 'dynamic_quant_nodes':len(dq),'quant_matmul_nodes':len(qmm),
                 'recovery_stat_differences':len(recovery)}
            if diffs:
                first=diffs[0]
                row['first_difference']={'baseline':tensor_stats(b[first]),'fault':tensor_stats(f[first])}
            row['passed']=structural and bool(diffs) and bool(dq) and bool(qmm) and not recovery
            # A broad window can contain unrelated persistent-state statistics.
            # Report the named target separately; never override whole-window failure.
            construct_path=next(n for n in z.namelist() if '/step0/' in n and n.endswith(f'/rank{rank}/construct.json'))
            construct=json.loads(z.read(construct_path))
            target='Module.language_model.model.layers.31.mlp.down_proj.AscendRowParallelLinear.forward.0'
            tdq=[k for k in dq if construct.get(k)==target]
            tqmm=[k for k in qmm if construct.get(k)==target]
            if len(tdq)==len(tqmm)==1:
                d,m=tdq[0],tqmm[0]
                row['target_local']={'dynamic_quant':d,'qmm':m,
                    'input_statistics_equal':tensor_stats(b[d]['input_args'])==tensor_stats(f[d]['input_args']),
                    'quantized_output_statistics_changed':tensor_stats(b[d]['output'])!=tensor_stats(f[d]['output']),
                    'qmm_output_statistics_changed':tensor_stats(b[m]['output'])!=tensor_stats(f[m]['output']),
                    'recovery_statistics_exact':all(tensor_stats(b[k])==tensor_stats(r[k]) for k in (d,m)),
                    'fault_scale_statistics':tensor_stats(f[d]['output'][1])}
            report['ranks'].append(row)
    report['passed']=all(r['passed'] for r in report['ranks'])
    return report

if __name__=='__main__':
    path=pathlib.Path(sys.argv[1]);result=compare(path)
    path.with_suffix('.review.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps({**result,'ranks':[{k:v for k,v in r.items() if k!='first_difference'} for r in result['ranks']]},indent=2))
