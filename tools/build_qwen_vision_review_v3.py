"""Actual Ascend visual patch Conv3d and the subsequent embedding consumer."""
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
from build_qwen_calibration_negatives_v3 import DOC,OUT


def main():
    base=json.loads((DOC/'p3-component-specs-20261210.json').read_bytes())['entries']
    contracts=[c for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts'] if c['role']=='vision.patch_conv3d'];assert len(contracts)==7
    archive=OUT/'qwen-dense-composed-graphs-v3.zip';receipt=json.loads((OUT/'qwen-dense-composed-graphs-v3.json').read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archive_sha256']
    graphs={};extras=[];pending=[]
    with zipfile.ZipFile(archive) as z:
        for image in ('026','qwen4'):
            raw=z.read(image+'.json');assert hashlib.sha256(raw).hexdigest()==receipt['graphs'][image]['sha256'];g=json.loads(raw)
            tree=SourceTree(SOURCE/image,json.loads((LOCAL/image/'manifest.json').read_bytes())['files'])
            embed='vllm.model_executor.models.qwen3_vl.Qwen3_VisionPatchEmbed';visual='vllm.model_executor.models.qwen3_vl.Qwen3_VisionTransformer'
            oot='vllm_ascend.ops.conv.AscendConv3dLayer.forward_oot';conv='vllm.model_executor.layers.conv.Conv3dLayer._forward_conv'
            symbols=[embed+'.__init__',embed+'.forward',visual+'.__init__',visual+'.forward',oot,conv]
            symbols+=['vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration.__init__']
            if image=='qwen4':symbols+=['vllm_ascend.models.qwen3_5_vl._AscendVLPreprocessMixin._process_image_input']
            g=compose(g,[calls(tree,s,g['image_digest']) for s in symbols])
            refs=[evidence(tree,s) for s in symbols+[g['root']]]
            for ref in refs:g['source_files'][ref['path']]=ref['sha256']
            for p,h in g['source_files'].items():assert hashlib.sha256((SOURCE/image/p).read_bytes()).hexdigest()==h
            def one(method,callee):
                cs=[c for c in g['calls'] if c['method']==method and c['callee']==callee];assert len(cs)==1,(image,method,callee,len(cs));return cs[0]
            projection=one(embed+'.forward','self.proj');dispatch=one(oot,'self._forward_conv');operation=one(conv,'F.conv3d')
            patch=one(visual+'.forward','self.patch_embed');block=one(visual+'.forward','blk')
            assert operation['arguments'][:3]==['x','self.weight','self.bias']
            source=(SOURCE/image/tree.resolve(visual+'.forward')['path']).read_text(encoding='utf-8')
            assert 'hidden_states = hidden_states + pos_embeds' in source
            spec=dict(image=image,image_digest=g['image_digest'],component='QwenDense.visual_patch_conv',
                boundary='actual visual.patch_embed.proj AscendConv3dLayer forward_oot -> inherited _forward_conv -> F.conv3d',
                producer='Patch embedding reshapes actual pixels into N,C,2,16,16 and invokes the source-bound Conv3d once',
                consumers=['real F.conv3d consumes selected private operands','patch embed consumes convolution output as flattened hidden rows','vision transformer adds positional embeddings then passes hidden rows to vision blocks'],
                binding='loaded visual tower, exact effective forward_oot selection; eager non-DP encoder; actual fresh pixel input must run Conv3d',
                recovery='Remove private operand/output substitutions after drain; weights and bias remain unchanged. Reset downstream request/encoder state or rebuild when reset cannot be proven.',
                conditions=['BF16 loaded 5D weight, kernel/stride (2,16,16), padding zero, dilation one, groups one','text-only, cached encoder output or precomputed image_embeds cannot supply a Conv3d hit','new-image raw and stock pixel preprocessing converge before this patch embed; preprocessing itself is outside this intervention'],
                semantics='Named visual arithmetic/operand/padding/output proxies at the real convolution. Preserve returned N,hidden,1,1,1 geometry and BF16 consumer dtype.',source_evidence=refs,runtime_qualification=False)
            extras.append(spec);graphs[image]=g
            def edge(p,c,m,why):return dict(kind='REVIEWED_INTERPROCEDURAL_JOIN',producer=p['id'],consumer=c['id'],argument_mapping=m,reason=why,evidence=refs)
            item=dict(component=spec['component'],component_entry=spec['boundary'],evidence=refs,
                producer_calls=[projection['id'],dispatch['id'],operation['id'],patch['id']],consumer_calls=[operation['id'],projection['id'],block['id']],
                consumer_mapping=[dict(spec_consumer=n,calls=[c['id']]) for n,c in zip(spec['consumers'],(operation,projection,block))],
                edges=[edge(projection,operation,{'reshaped pixels':'F.conv3d x'},'Actual CustomOp dispatch is checked against forward_oot, which unconditionally selects _forward_conv, even if the upstream enable_linear option exists.'),
                       edge(dispatch,operation,{'x':'F.conv3d x'},'The Ascend forward_oot returns _forward_conv; the selected implementation invokes the real convolution with original module parameters or private substitutions.'),
                       edge(operation,projection,{'convolution output':'patch_embed hidden view'},'The projection return is flattened to L by hidden_size with no extra data consumer.'),
                       edge(patch,block,{'patch hidden':'hidden + positional embeddings -> unsqueeze -> first and subsequent blocks'},'The first block consumes the patch result after positional addition; later blocks consume the previous result. No claim that each block directly consumes raw convolution output.')])
            meanings=dict(component_protocol=spec['producer'],producer_consumer='; '.join(spec['consumers']),sharing='Private call operands/output; original convolution weight and bias unchanged. Encoder caching cannot substitute for an actual invocation.',unique_boundary='Exactly the loaded visual.patch_embed.proj and source-pinned patch/vision callables; wrong forward_oot, missing tower and unrelated Conv3d are refused.',lifecycle_recovery=spec['recovery'])
            checks={k:dict(state='MATCHED',reason=v,evidence=refs,confidence='MEDIUM') for k,v in meanings.items()}
            checks['sharing'].update(storage_owners=['original read-only convolution parameters','private request operand/output'],alias_policy='no permanent model parameter mutation')
            checks['unique_boundary'].update(binding_phase=spec['binding'],target_identity_rule='exact visual tower and patch projection; actual OOT callable and geometry')
            checks['lifecycle_recovery'].update(lifetime='single visual forward plus downstream request state',recovery_action=spec['recovery'],recovery_owner='injector and all-worker reset owner')
            for c in contracts:
                review=dict(contract=c['id'],graph_sha256=digest(g),implementation=g['root'],image_digest=g['image_digest'],selection=c['selection'],source_evidence=refs,
                    boundaries={b:copy.deepcopy(item) for b in c['boundary_types']},condition_reviews=checks,runtime_requirement='qwen_visual_patch')
                pending.append((image,c,g,review))
    specs=base+extras;results=[]
    for image,c,g,review in pending:
        review['specifications_sha256']=digest(specs);results.append(dict(image=image,internal_name=c['id'],review=review,facts=compile_facts(c,g,specs,review),prediction='NOT_FROZEN'))
    supplement=OUT/'qwen-vision-component-specs-v3.json';supplement.write_text(json.dumps(dict(entries=extras,base_sha256=digest(base)),indent=2)+'\n')
    archive=OUT/'qwen-vision-composed-graphs-v3.zip';records={}
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for image,g in graphs.items():
            raw=(json.dumps(g,sort_keys=True,separators=(',',':'))+'\n').encode();z.writestr(image+'.json',raw);records[image]=dict(sha256=hashlib.sha256(raw).hexdigest())
    receipt=OUT/'qwen-vision-composed-graphs-v3.json';receipt.write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),graphs=records),indent=2)+'\n')
    (OUT/'qwen-vision-semantic-review-v3.json').write_text(json.dumps(dict(results=results,graph_archive=archive.name,graph_receipt=receipt.name,specification_supplement=supplement.name,qualification_granted=False),indent=2)+'\n')
    print(json.dumps(dict(compiled=len(results),frozen=False)))


if __name__=='__main__':main()
