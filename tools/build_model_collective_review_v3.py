"""Standard TP reduction joins for GLM and V2; no EP or native coverage inferred."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.function_slice import calls
from framework_analysis.graph_composition import compose
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from build_model_runner_graphs_v3 import ROOT,OUT


def main(model_key):
    assert model_key in ('glm','v2lite','qwen38')
    stem={'glm':'glm-runner-composed-graphs-v3','v2lite':'v2lite-weight-composed-graphs-v3','qwen38':'qwen-projection-composed-graphs-v3'}[model_key]
    archive=OUT/(stem+'.zip');receipt=json.loads((OUT/(stem+'.json')).read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    specs=json.loads((OUT.parent/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['kind']=='communication']
    results=[];raws={};records={}
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            linear='vllm.model_executor.layers.linear.RowParallelLinear.forward'
            coordinator='vllm.distributed.parallel_state.GroupCoordinator'
            base='vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase.all_reduce'
            bridge='vllm.distributed.communication_op.tensor_model_parallel_all_reduce'
            custom='vllm.distributed.parallel_state.all_reduce'
            npu='vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator'
            symbols=[linear,bridge,coordinator+'.all_reduce',coordinator+'._all_reduce_out_place',custom,base]
            if image=='qwen4':symbols.append(npu+'.all_reduce')
            slices={s:calls(tree,s,g['image_digest']) for s in symbols}
            g=compose(g,list(slices.values()))
            root=('vllm.model_executor.models.glm4.Glm4ForCausalLM' if model_key=='glm' else 'vllm.model_executor.models.deepseek_v2.DeepseekV2ForCausalLM')
            if model_key=='qwen38':root=g['root']
            refs=[evidence(tree,s) for s in symbols+[root if model_key=='qwen38' else root+'.__init__',npu,'vllm.distributed.parallel_state.get_world_group']]
            for r in refs:g['source_files'][r['path']]=r['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            def select(method,callee):
                selected=[c for c in slices[method]['calls'] if c['callee']==callee]
                assert len(selected)==1,(method,callee,len(selected));return selected[0]
            produced=select(linear,'tensor_model_parallel_all_reduce')
            entered=select(bridge,'get_tp_group().all_reduce')
            reduced=select(base,'dist.all_reduce')
            returned=select(coordinator+'.all_reduce','self._all_reduce_out_place')
            spec=next(s for s in specs if s['image']==image and s['component']=='communication.TP_collective')
            edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=r,evidence=refs) for p,c,m,r in (
                (produced,entered,{'output_parallel':'input_ of actual TP coordinator'},'Row-parallel local contribution is reduced only when reduce_results and TP size > 1; actual TP object is checked live.'),
                (entered,reduced,{'private input buffer':'standard NPU communicator -> same process group dist.all_reduce'},'Both custom-op and direct coordinator routes converge on the selected NPU communicator. The new-image quantized_ar branch is explicitly disabled; no DBO overlap.'),
                (entered,returned,{'completed collective output':'coordinator return -> row-parallel caller output'},'The synchronous standard reduction mutates only the supplied private buffer and returns the completed tensor to the caller. Native variant must additionally prove the real pinned HCCL call.'))]
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[produced['id'],entered['id']],consumer_calls=[entered['id'],reduced['id'],returned['id']],edges=edges,
                consumer_mapping=[dict(spec_consumer=spec['consumers'][0],calls=[entered['id'],reduced['id']]),dict(spec_consumer=spec['consumers'][1],calls=[returned['id']])])
            descriptions=dict(component_protocol='Actual GroupCoordinator, standard NPU communicator and process group form one reviewed TP reduction chain; BF16/eager, DBO and alternative quantized reduction disabled.',
                producer_consumer='Local projection contribution enters actual TP peers and returns to the original numeric caller. This does not claim all model communications, EP routing, reduce-scatter or point-to-point coverage.',
                sharing='Entry and Native providers pass a private full buffer. Original caller storage is preserved; every actual data-group member agrees on shape, dtype, recipe and sequence before the collective.',
                unique_boundary='Exactly @tp for the actual get_tp_group object; all-worker RPC membership is tracked separately from per-step TP membership. A world/control group must never replace the data group.',
                lifecycle_recovery='Complete synchronous reduction; restore original entry wrapper and release private/Native buffers. All-worker control receipts and boot identities are mandatory. Unknown collective completion requires instance recovery, not replay.')
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in descriptions.items()}
            checks['sharing'].update(storage_owners=['private send buffer per data-group member'],alias_policy='original caller buffer unchanged')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='actual TP coordinator, communicator/process-group identity and distinct all-worker RPC membership')
            checks['lifecycle_recovery'].update(lifetime='one synchronous collective',recovery_action=descriptions['lifecycle_recovery'],recovery_owner='all data-group peers plus all-worker host control')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),specifications_sha256=digest(specs),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],
                    source_evidence=refs,condition_reviews=copy.deepcopy(checks),boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},
                    runtime_preflight='collective_protocol.check',native_requirement='Pinned ABI library preloaded and actual HCCL interception proved per call' if c['id'].endswith('.native') else None)
                results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN',qualification_granted=False))
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw;records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    archive=OUT/(model_key+'-collective-composed-graphs-v3.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,raw in raws.items():z.writestr(image+'.json',raw)
    rec=OUT/(model_key+'-collective-composed-graphs-v3.json');rec.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/(model_key+'-collective-semantic-review-v3.json')).write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=rec.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(model=model_key,compiled=len(results),frozen=False)))


if __name__=='__main__':
    main('glm');main('v2lite')
