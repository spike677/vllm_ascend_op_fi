"""Review the actual MLA o_proj parameter path, not the inactive MHA branch."""
import copy
import hashlib
import json
import zipfile
from framework_analysis.composition_v3 import compile_facts,digest
from framework_analysis.graph_composition import compose
from framework_analysis.graph import graph
from framework_analysis.profile_review import evidence
from framework_analysis.sources import SourceTree
from prepare_p3_static_sources import SOURCE,LOCAL
from build_model_runner_graphs_v3 import ROOT,OUT


def main():
    base=json.loads((OUT.parent/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']=='attention.output_projection']
    metadata=ROOT/'.codex-tmp/v2lite-prediction-20261211'
    config=json.loads((metadata/'config.json').read_bytes());quant=json.loads((metadata/'quant_model_description.json').read_bytes())
    assert config['architectures']==['DeepseekV2ForCausalLM']
    assert all(quant[f'model.layers.{i}.self_attn.o_proj.weight']=='W8A8_DYNAMIC' for i in range(config['num_hidden_layers']))
    receipt=json.loads((OUT/'v2lite-model-runner-graphs-v3.json').read_bytes());archive=OUT/'v2lite-model-runner-graphs-v3.zip'
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    extras=[];packets=[];raws={};records={}
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            model='vllm.model_executor.models.deepseek_v2.DeepseekV2MLAAttention'
            wrapper='vllm_ascend.ops.mla.AscendMultiHeadLatentAttention'
            backend='vllm_ascend.attention.mla_v1.AscendMLAImpl'
            linear='vllm.model_executor.layers.linear.RowParallelLinear'
            quantmod='vllm_ascend.quantization.methods.'+('w8a8_dynamic' if image=='026' else 'w8a8.w8a8_dynamic')
            scheme=quantmod+'.AscendW8A8DynamicLinearMethod'
            selected={model:['__init__','forward'],wrapper:['__init__'],backend:['__init__','forward'],linear:['forward'],scheme:['apply','process_weights_after_loading']}
            for root,methods in selected.items():
                supplement=graph(tree,root,class_budget=1);supplement['image_digest']=g['image_digest']
                wanted={root+'.'+m for m in methods}
                supplement['calls']=[c for c in supplement['calls'] if c['method'] in wanted]
                ids={c['id'] for c in supplement['calls']}
                supplement['data_flow']=[f for f in supplement['data_flow'] if f['producer'] in ids and f['consumer'] in ids]
                # Only method slices are added. Class discovery is not needed
                # to manufacture aliases or infer numeric consumer joins.
                supplement['classes']=[];supplement['explicit_method_slice']=sorted(wanted)
                g=compose(g,[supplement])
            symbols=[root+'.'+m for root,methods in selected.items() for m in methods]+[
                'vllm_ascend.ops.linear.AscendRowParallelLinear.forward','vllm_ascend.ops.linear_op._get_row_parallel_op']
            if image=='qwen4':symbols.append('vllm.model_executor.layers.linear.apply_flattened')
            refs=[evidence(tree,s) for s in symbols]
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for path,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/path).read_bytes()).hexdigest()==h
            def one(method,callee):
                rows=[c for c in g['calls'] if c['method']==method and c['callee']==callee]
                assert len(rows)==1,(image,method,callee,len(rows));return rows[0]
            make=one(model+'.__init__','RowParallelLinear')
            project=one(backend+'.forward','self.o_proj')
            if image=='026':
                apply=one(linear+'.forward','self.quant_method.apply')
            else:
                bound=one(linear+'.forward','partial')
                assert bound['arguments']==['self.quant_method.apply','self'] and bound['keywords']=={'bias':'bias_'}
                apply=one(linear+'.forward','apply_flattened')
                assert apply['arguments']==['apply','input_parallel']
            qmm=[c for c in g['calls'] if c['method']==scheme+'.apply' and c['callee']=='torch_npu.npu_quant_matmul']
            # 0.26 has two chunked QMM calls; only its unchunked call is used.
            qmm=[c for c in qmm if not any('chunk' in cond and not cond.startswith('not (') for cond in c['conditions'])]
            if len(qmm)!=1:
                qmm=[c for c in qmm if c['arguments'][:3]==['quantized_x','layer.weight','layer.weight_scale']]
            assert len(qmm)==1,(image,qmm);qmm=qmm[0]
            spec=dict(image=image,image_digest=g['image_digest'],component='MLA.o_proj_parameter_reader',
                boundary='DeepseekV2MLAAttention.o_proj -> identical AscendMLAImpl.o_proj -> standard RowParallelLinear -> W8A8 QMM',
                producer='Loaded INT8 o_proj weight and BF16 scale; FP32 derived scale is restored with its owner, not counted as a numeric reader when unused.',
                consumers=['actual MLA backend o_proj call','standard row-parallel quant_method.apply','unchunked W8A8 QMM weight and scale'],
                returns='Local projection followed by standard TP reduction, assigned to the MLA output buffer',
                binding='After load, patches and weight postprocessing; before arm, verify the same projection object through all aliases',
                recovery='Snapshot exact weight storage or both scale representations; drain all readers, restore exact bytes and reset downstream request state or rebuild.',
                conditions=['dense MLA','ordinary TP; no custom o_proj parallel op','W8A8_DYNAMIC INT8 storage','no chunking or instance callable override'],
                semantics='Parameter mutation on the actual local MLA output projection, not a perturbation of the final layer output.',source_evidence=refs,runtime_qualification=False)
            extras.append(spec)
            edges=[dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=r,evidence=refs) for p,c,m,r in (
                (make,project,{'constructor.return':'self.o_proj -> MLAModules.o_proj -> backend.kwargs[o_proj]'},'The wrapper passes the identical projection module to the dense MLA backend. Live identity guards reject copied or replaced aliases.'),
                (project,apply,{'o_proj_input':'RowParallelLinear.forward.input_'},'With custom_op=None and input_is_parallel=True, the actual module executes the inherited row-parallel quant_method.apply path.'),
                (apply,qmm,{'layer':'same projection object','layer.weight':'QMM argument 1','layer.weight_scale':'QMM argument 2'},'The sealed W8A8 implementation reads loaded parameter storage directly; no expert weight bank or cached transformed copy replaces it.'))]
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[make['id'],project['id'],apply['id']],consumer_calls=[project['id'],apply['id'],qmm['id']],edges=edges,
                consumer_mapping=[dict(spec_consumer=n,calls=[c['id']]) for n,c in zip(spec['consumers'],(project,apply,qmm))])
            meanings=dict(component_protocol='Loaded W8A8 dynamic local projection storage and existing snapshot-based weight injector match; live dtype, scheme, format and budget checks remain mandatory.',
                producer_consumer='Constructor, MLAModules alias, dense MLA backend, ordinary RowParallelLinear and QMM are explicitly joined; the inactive DeepseekV2Attention MHA path is not used as evidence.',
                sharing='Projection aliases must refer to one module, deduplicated by object. Reject cross-layer shared storage. Scale and derived FP32 representation share restoration ownership; only actual QMM operands count as readers.',
                unique_boundary='One actual o_proj in each decoder layer; no OTP/custom operator, weight-switch or chunk branch. Runtime compares object aliases and selected bound methods.',
                lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['each actual o_proj parameter','scale and FP32 derived representation'],alias_policy='same module aliases; no cross-layer parameter sharing')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact source, object, callable, ordinary TP and W8A8 scheme')
            checks['lifecycle_recovery'].update(lifetime='enabled owner lease and downstream request cache',recovery_action=spec['recovery'],recovery_owner='parameter snapshot owner and request-state owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],
                    source_evidence=refs,boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=copy.deepcopy(checks),runtime_requirement='mla_projection_weight',qualification_granted=False)
                packets.append(dict(image=image,internal_name=c['id'],review=review,_graph=g,_contract=c,runtime_registry_join='PENDING',prediction='NOT_FROZEN'))
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();raws[image]=raw;records[image]=dict(sha256=hashlib.sha256(raw).hexdigest(),calls=len(g['calls']))
    archive=OUT/'v2lite-weight-composed-graphs-v3.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,raw in raws.items():z.writestr(image+'.json',raw)
    (OUT/'v2lite-weight-composed-graphs-v3.json').write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    supplement=OUT/'v2lite-weight-component-specs-v3.json';specs=base+extras
    supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base),qualification_granted=False),indent=2)+'\n')
    for packet in packets:
        packet['review']['specifications_sha256']=digest(specs)
        packet['facts']=compile_facts(packet.pop('_contract'),packet.pop('_graph'),specs,packet['review'])
    (OUT/'v2lite-weight-semantic-review-v3.json').write_text(json.dumps(dict(results=packets,graph_archive=archive.name,
        graph_receipt='v2lite-weight-composed-graphs-v3.json',specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(packets),prediction='NOT_FROZEN')))


if __name__=='__main__':main()
