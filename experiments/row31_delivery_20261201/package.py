"""Package the four reviewed row31 configurations; no full runtime replacement."""
import gzip,hashlib,json,subprocess,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
E=REPO/'docs/worker_core_v1/rows31_34_qwen38_evidence_20261130'
def sha(b):return hashlib.sha256(b).hexdigest()
def data(v):return (json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode()
selected=['fault_injection/engines/quant_path31.py','fault_injection/engines/splitk_cast.py','fault_injection/quant_rows_contract.py','fault_injection/sites/quant_call.py','src/demoncat/runtime/vllm_ascend/worker_extension/quant_rows_binding.py']
files={'port/'+n:(REPO/n).read_bytes() for n in selected}
proof=[]
for case in ('a3','b1','c2','d1'):
    manifest=json.loads(gzip.decompress((E/case/'source-manifest.json.gz').read_bytes()))
    pins={r['path']:r['sha256'] for r in manifest['files']}
    for n in selected:assert sha((REPO/n).read_bytes())==pins[n],(case,n)
    review=json.loads((E/case/'review.json').read_bytes());assert review['status']=='PASSED' and not review['issues']
    assert {r['rank'] for r in review['rank_reviews']}=={0,1}
    owners=None
    for rank in review['rank_reviews']:
        rr=rank['review'];assert rr['mechanism'].startswith('31.') and len(rr['scopes'])==2
        ids=[s['owner'] for s in rr['scopes']];assert len(set(ids))==2
        if owners is not None:assert ids==owners
        owners=ids
        for s in rr['scopes']:
            assert s['coverage']['failed']==0 and s['coverage']['observed']==1216
            assert all(s['coverage'][k]==4 for k in ('eligible','attempted','applied','changed','consumed','restored'))
            assert all(s[k] for k in ('off_health_exact','resources_zero','bytes_restored','negative_controls_passed','fault_top5_changed'))
    proof.append(dict(case=case,owners=owners,selected_source_byte_equal=True,receipt_sha256=review['rank_reviews'][0]['review']['receipt_sha256']))
    for name in ('review.json','launch.json','originals.json','exit.json','source-manifest.json.gz'):
        files['validation/'+case+'/'+name]=(E/case/name).read_bytes()
for n in ('configs.json','row31_config.py','preflight.py','test_delivery.py'):
    files['tools/'+n]=(HERE/n).read_bytes()
files['validation/cpu.json']=(HERE/'cpu.json').read_bytes()
files['validation/a2-source-reuse.json']=data(proof)
files['docs/row31_20261201_handoff.md']=(REPO/'docs/worker_core_v1/row31_20261201_handoff.md').read_bytes()
routes=['fault_injection/'+n+'.py' for n in ('catalog','continuous_contract','delivery_scope','product_contract','request_plan')]+['src/demoncat/runtime/vllm_ascend/worker_extension/'+n+'.py' for n in ('registry','continuous_binding','product_request')]
files['dependency-and-identity.json']=data(dict(port_files=[dict(path=n,sha256=sha((REPO/n).read_bytes())) for n in selected],
    existing_routes=[dict(path=n,blue_reference_sha256=sha((REPO/n).read_bytes()),instruction='Port only the two row31 routes; do not replace whole file or enable row34') for n in routes],
    receiver_dependencies=['fault_injection.actions','fault_injection.effect_summary','fault_injection.engines.region_lease','fault_injection.sites.projection39','fault_injection.sites.mla28','demoncat.runtime.vllm_ascend.worker_extension.serving_context','demoncat.runtime.vllm_ascend.worker_extension.continuous_model','demoncat.runtime.vllm_ascend.worker_extension.v026_text_observer'],
    identity_changes=True,yellow_r4_identity_preserved=False,row34_delivery=False,shared_dependencies_contain_historical_row34_code=True))
files['source_manifest.json']=data({n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(files.items()) if n.startswith(('port/','tools/'))})
files['delivery.json']=data(dict(schema='blue.row31.delivery.v1',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
    a2_milestone='56cd2952',format='PORT_SOURCE_AND_EVIDENCE_NOT_RUNTIME_REPLACEMENT',
    configs=json.loads(files['tools/configs.json'])['configs'],source_manifest_sha256=sha(files['source_manifest.json']),
    row34='PAUSED_NOT_DELIVERED',a2='FOUR_CONFIGS_TWO_OWNERS_TP2_WORKER_ACCEPTANCE_PASSED',a3='CLOSED_PENDING_PORT_AND_ACCEPTANCE',
    product_http_acceptance='NOT_PROVEN_BY_THESE_WORKER_RECEIPTS',new_npu_run=False,production_files_modified=False,qualification_granted=False))
files['manifest.json']=data({n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(files.items())})
out=REPO/'releases/blue-row31-20261201-r1';out.mkdir(exist_ok=False);(out/'.gitattributes').write_bytes(b'* -text\n')
zpath=out/'blue-row31-20261201-r1.zip'
with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for n,b in sorted(files.items()):
        info=zipfile.ZipInfo(n,(2026,12,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;z.writestr(info,b)
with zipfile.ZipFile(zpath) as z:
    assert z.testzip() is None
    for n,b in files.items():assert z.read(n)==b
for n in ('manifest.json','delivery.json','source_manifest.json'):(out/n).write_bytes(files[n])
(out/'SHA256SUMS').write_bytes(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in (zpath,out/'manifest.json',out/'delivery.json',out/'source_manifest.json')).encode())
print((out/'SHA256SUMS').read_text())
