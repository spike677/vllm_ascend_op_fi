"""Verify V4.1 source assumptions and compare loaded software without granting eligibility."""
from pathlib import Path
import sys
import tarfile

from q4_compare19 import O, check, digest, pack, read, sha

DEST=O/'upgrade19'
FILES={
    'vllm_ascend/worker/v1/model_runner.py': {
        1386:'def _prepare_inputs(',1541:'self.query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens',
        1641:'self.req_indices.np[:total_num_scheduled_tokens] = req_indices',
        1646:'self.num_scheduled_tokens.np[:num_reqs] = num_scheduled_tokens',
        2479:'self._prepare_inputs('},
    'vllm_ascend/models/deepseek_v41/indexer.py':{
        68:'self.wq_b = ReplicatedLinear(',157:'self.project_query(qr)',
        178:'self._output(self.wq_b, qr).unflatten'},
    'vllm_ascend/quantization/methods/w8a8/w8a8_dynamic.py':{
        101:'torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)',
        117:'torch_npu.npu_dynamic_quant(x, dst_type=self.act_quant_type)',
        124:'torch_npu.npu_quant_matmul(',128:'pertoken_scale=pertoken_scale'},
    'vllm/v1/worker/gpu_input_batch.py':{315:'def req_ids',1104:'def num_reqs'},
    'vllm/v1/worker/gpu_model_runner.py':{796:'self.req_indices =',799:'self.num_scheduled_tokens ='},
}
SHARED=('primitives','quant','quant_squeeze','quant_squeeze_evidence','quant_squeeze_join',
        'quant_squeeze_v2','readonly_v2_rows')


def source(root):
    manifest=read(root/'manifest.json')
    path=root/'sources.tar.gz'
    check(digest(path)==manifest['archive_sha256'],'ARCHIVE')
    entries={}
    with tarfile.open(path,'r|gz') as tar:
        for item in tar:
            if item.name not in FILES:continue
            code=tar.extractfile(item).read()
            check(item.name not in entries and sha(code)==manifest['files'][item.name]['sha256'],'FILE')
            lines=code.decode().splitlines()
            for n,text in FILES[item.name].items():
                check(text in lines[n-1],'REVIEW_SOURCE_LINE_'+str(n))
            entries[item.name]=sha(code)
    check(set(entries)==set(FILES),'INCOMPLETE')
    return dict(archive_sha256=manifest['archive_sha256'],image_id=manifest['image_id'],files=entries)


def compare(root_a2,root_a3,build,devices):
    a2,a3=source(root_a2),source(root_a3)
    check(a2['image_id']!=a3['image_id'] and a2['files']==a3['files'],'V1_DIFFERENCE')
    check(a3['image_id']==read(DEST/'service-v41-a3.json')['image_id'],'A3_ID')
    match={}
    for path in devices:
        trial=read(path)
        check(trial['kind']=='device' and trial['state']['image']==read(DEST/'service-q4-a2.json')['image_id'],'DEVICE')
        loaded=trial['installed']['loaded']
        shared={}
        for k in SHARED:
            entry=loaded['fault_injection.b3.'+k]
            rel='fault_injection/b3/'+k+'.py'
            check(entry['path'].endswith('/site-packages/'+rel) and
                  entry['sha256']==build['loaded'][rel],'LOADED_'+k)
            shared[rel]=entry['sha256']
        match[path.name]=dict(archive=trial['archive_sha256'],state=trial['state']['phase'],
                              trial_wheel=trial['wheel'],equal_files=shared)
    return dict(v41_v1_sources=dict(a2=a2,a3=a3,lines=FILES),q4_a2=match,
                installed_project=build['wheel_sha256'],same_distribution=False,
                production_route_verified=False,qualification_granted=False)


if __name__=='__main__':
    root_a2,root_a3,build,output,*devices=map(Path,sys.argv[1:])
    check(devices and len({p.name for p in devices})==len(devices),'RECEIPTS')
    data=pack(compare(root_a2,root_a3,read(build),devices))
    check(not output.exists() or output.read_bytes()==data,'RECEIPT_DRIFT')
    output.write_bytes(data)
    print(output.name,sha(data))
