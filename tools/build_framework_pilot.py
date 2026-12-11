"""Build the three-model developer trial, never a published runtime Catalog."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

from framework_analysis.sources import SourceTree
from framework_analysis.support import predict
from framework_analysis.profile_review import evidence, validate
from framework_analysis.framework_profile import oot_protocol
from framework_pilot_semantics import proposals
from generate_p3_framework_read_rules import DOC, IMAGES
from prepare_p3_static_sources import SOURCE, LOCAL

ROOT = Path(__file__).resolve().parents[1]
TRIALS = (
    ('qwen38', '026', 'Qwen3_5ForConditionalGeneration', 'upstream'),
    ('qwen4', 'qwen4', 'Qwen4MoeForConditionalGeneration', 'ascend'),
    ('deepseek_v41', 'qwen4', 'DeepseekV41ForCausalLM', 'ascend'),
)


def read(path): return json.loads(Path(path).read_bytes())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode())


def build(graph_root, product, destination):
    graph_root, product, destination = map(Path, (graph_root, product, destination))
    registry_path = product / 'fault_injection/b3/component_rules.py'
    registry = next(ast.literal_eval(n.value) for n in ast.parse(registry_path.read_bytes()).body
                    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'REGISTRY' for t in n.targets))
    catalogue_path = DOC / 'p3-base65-catalogue-20261210.json'
    catalogue = read(catalogue_path)
    reviews = proposals()
    summary = []; sources = {}; discoveries = {}; archive_files = {}; outputs = []
    for key, stack, architecture, origin in TRIALS:
        if stack not in sources:
            manifest_path = LOCAL / stack / 'manifest.json'
            receipt = read(LOCAL / stack / 'receipt.json')
            if receipt['manifest_sha256'] != sha(manifest_path) or receipt['image'] != IMAGES[stack]:
                raise ValueError('SOURCE_MANIFEST_IDENTITY')
            sources[stack] = SourceTree(SOURCE / stack, read(manifest_path)['files'])
            discovery_path = graph_root / stack / 'discovery.json'
            discovery = discoveries[stack] = read(discovery_path)
            if discovery['snapshot_manifest_sha256'] != sha(manifest_path) or discovery['image_digest'] != IMAGES[stack]:
                raise ValueError('GRAPH_SNAPSHOT_IDENTITY')
            archive_files[stack+'/discovery.json'] = discovery_path.read_bytes()
            framework = dict(schema='dcat.developer-framework-profile.v1', id=stack, image_digest=IMAGES[stack],
                source_manifest_sha256=sha(manifest_path), source_archive_sha256=receipt['archive_sha256'],
                interface_rules=read(DOC/f'p3-framework-read-rules-{stack}-20261210.json'),
                component_protocols=registry['images'][IMAGES[stack]]['protocols'],
                oot_protocol=oot_protocol(sources[stack]),
                stack_versions={name:dict(value=None, status='NOT_JOINED_IN_THIS_PILOT') for name in
                    ('vllm','vllm_ascend_commit','torch','torch_npu','cann_toolkit','cann_ops','driver','firmware','hardware')},
                status='DEVELOPMENT_SOURCE_PROFILE', executable=False, qualification_granted=False)
            path = destination/'framework_profiles'/f'{stack}.json';write(path,framework);outputs.append(path)
        source, discovery = sources[stack], discoveries[stack]
        registered = next(r for r in discovery['architectures'] if r['architecture'] == architecture)
        choice = next(c for c in registered['candidates'] if c['origin'] == origin)
        index = next(g for g in discovery['graph_index'] if g['architecture'] == architecture and g['implementation'] == choice['implementation'])
        graph_path = graph_root/stack/index['path']
        if sha(graph_path) != index['sha256']:
            raise ValueError('GRAPH_SHA_CHANGED')
        graph = read(graph_path)
        if any(g['reason']=='GRAPH_CLASS_BUDGET' for g in graph['unresolved']):
            raise ValueError('PILOT_GRAPH_BUDGET_INCOMPLETE')
        archive_files[stack+'/'+index['path']] = graph_path.read_bytes()
        prediction = predict(graph, catalogue, registry, IMAGES[stack])
        prediction['inputs'] = dict(graph_sha256=sha(graph_path), catalogue_sha256=sha(catalogue_path),
                                    component_registry_sha256=sha(registry_path))
        prediction_path = destination/'predictions'/f'{key}.json';write(prediction_path,prediction);outputs.append(prediction_path)
        components = reviews[key]
        for c in components:
            c['evidence'] = [evidence(source,s) for s in c.pop('symbols')]
            c['automatic_graph_join'] = [dict(symbol=r['symbol'],
                status='CLASS_REACHED' if any(r['symbol']==n['symbol'] or r['symbol'].startswith(n['symbol']+'.')
                                            for n in graph['classes']) else 'SOURCE_REVIEW_ADDITION') for r in c['evidence']]
        profile = dict(schema='dcat.developer-model-profile.v1', id=key, architecture=architecture,
            implementation=graph['root'], image_digest=IMAGES[stack], framework_profile=stack,
            registration=choice, config_status=graph['config_status'], config_inputs=graph['config_inputs'],
            graph_sha256=sha(graph_path), graph_path=stack+'/'+index['path'], components=components,
            status='AI_SOURCE_PROPOSAL_PENDING_ENGINEERING_REVIEW', executable=False, qualification_granted=False,
            supported_faults=[], use='developer review only; not runtime registry input')
        receipt = validate(source,graph,profile)
        profile_path=destination/'model_profiles'/f'{key}.json';write(profile_path,profile);outputs.append(profile_path)
        path=destination/'reviews'/f'{key}.json';write(path,receipt);outputs.append(path)
        # These carry boundary/data/lifetime requirements and still grant no action.
        adapter=dict(schema='dcat.fault-adapter-proposals.v1',model_profile=key,
            components=[dict(c,profile_id=key) for c in components], executable=False,qualification_granted=False)
        path=destination/'fault_adapter_proposals'/f'{key}.json';write(path,adapter);outputs.append(path)
        summary.append(dict(model=key,architecture=architecture,classes=len(graph['classes']),calls=len(graph['calls']),
            lexical_flows=len(graph['data_flow']),patch_candidates=len(graph['patch_candidates']),
            semantic_components=len(components),source_checks=len(receipt['checks']),status=receipt['status'],
            config_status=graph['config_status'],candidate_counts=prediction['counts'],
            contract_associations=prediction['contract_associations'],unique_public_names=prediction['unique_public_names'],
            automatic_graph_join_counts={state:sum(r['status']==state for c in components for r in c['automatic_graph_join'])
                for state in ('CLASS_REACHED','SOURCE_REVIEW_ADDITION')},
            model_profile_sha256=sha(profile_path),qualification_granted=False))
    # Keep the conditional upstream DeepSeek resolution as an explicit non-selection.
    for stack, discovery in discoveries.items():
        for index in discovery['graph_index']:
            archive_files.setdefault(stack+'/'+index['path'], (graph_root/stack/index['path']).read_bytes())
    archive = destination/'component-graphs.zip'
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name, raw in sorted(archive_files.items()):
            info=zipfile.ZipInfo(name,date_time=(2026,12,11,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,raw)
    outputs.append(archive)
    result=dict(schema='dcat.three-model-developer-pilot.v1',trials=summary,
        discovery_counts={s:len(d['architectures']) for s,d in discoveries.items()},
        evidence_archive_sha256=sha(archive),semantic_fixture_sha256=sha(ROOT/'tools/framework_pilot_semantics.py'),
        analyzer_sources={p.relative_to(ROOT).as_posix():sha(p) for p in sorted([
            *(ROOT/'tools/framework_analysis').glob('*.py'),
            *(ROOT/'tools'/n for n in ('p3_architecture_wiring.py','p3_version_support.py','p3_static_registry.py',
                                      'build_framework_pilot.py','framework_pilot_semantics.py'))])},
        runtime_catalog_released=False,models_loaded=False,npu_used=False,qualification_granted=False,
        scope='Three-model CPU/source experiment; source-reference validation is not semantic approval or runtime qualification.')
    path=destination/'summary.json';write(path,result);outputs.append(path)
    write(destination/'manifest.json',{str(p.relative_to(destination)):sha(p) for p in outputs})
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--graphs',required=True);p.add_argument('--product',required=True)
    p.add_argument('--output',required=True);a=p.parse_args();build(a.graphs,a.product,a.output)
