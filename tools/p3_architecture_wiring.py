"""Framework-driven entry point. Historical M1 is in p3_architecture_wiring_m1."""
import argparse
import hashlib
import json
from pathlib import Path
from framework_analysis.sources import SourceTree
from framework_analysis.discovery import discover
from framework_analysis.graph import graph
from prepare_p3_static_sources import SOURCE, LOCAL
from generate_p3_framework_read_rules import DOC, IMAGES


def read(path):return json.loads(Path(path).read_bytes())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(profile, architectures, config_paths, output, class_budget=96, registration_modules=()):
    tool_root=Path(__file__).parent
    analyzer_identity={p.relative_to(tool_root).as_posix():sha(p) for p in sorted([
        * (tool_root/'framework_analysis').glob('*.py'),Path(__file__),tool_root/'p3_static_registry.py'])}
    manifest_path=LOCAL/profile/'manifest.json';receipt=read(LOCAL/profile/'receipt.json')
    if sha(manifest_path)!=receipt['manifest_sha256'] or receipt['image']!=IMAGES[profile]:
        raise ValueError('ARCHIVE_MANIFEST_IDENTITY')
    source=SourceTree(SOURCE/profile,read(manifest_path)['files'])
    patch_path=DOC/f'p3-architecture-registry-{profile}-20261210.json'
    patch_inventory=read(patch_path)
    if patch_inventory['image_digest']!=IMAGES[profile]:raise ValueError('PATCH_IMAGE_IDENTITY')
    configs=[read(path) for path in config_paths]
    inventory=discover(source,cached_patches=patch_inventory['patches'],configs=configs,additional_modules=registration_modules)
    inventory.update(image_digest=IMAGES[profile],snapshot_manifest_sha256=sha(manifest_path),
                     analyzer_source_sha256=analyzer_identity,
                     reused_patch_inventory=dict(path=str(patch_path.relative_to(DOC.parent.parent)),sha256=sha(patch_path)))
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    selected=set(architectures)
    for config in configs:selected.update(config.get('architectures',[]))
    graph_index=[];by_name={r['architecture']:r for r in inventory['architectures']}
    for name in sorted(selected):
        registration=by_name.get(name)
        if registration is None:
            graph_index.append(dict(architecture=name,status='NOT_REGISTERED_IN_SNAPSHOT'));continue
        for candidate in registration['candidates']:
            result=graph(source,candidate['implementation'],class_budget=class_budget,patches=inventory['patches'])
            matching_configs=[p for p,c in zip(config_paths,configs) if name in c.get('architectures',[])]
            result.update(architecture=name,registration=candidate,image_digest=IMAGES[profile],
                analyzer_source_sha256=analyzer_identity,
                config_status='CONFIG_SUPPLIED_BRANCHES_UNBOUND' if matching_configs else 'CONFIG_NOT_SUPPLIED',
                config_inputs=[dict(path=str(p),sha256=sha(p)) for p in matching_configs])
            filename=hashlib.sha256((name+'\0'+candidate['implementation']).encode()).hexdigest()[:20]+'.json'
            path=output/'graphs'/filename;path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
            graph_index.append(dict(architecture=name,implementation=candidate['implementation'],
                path='graphs/'+filename,sha256=sha(path),classes=len(result['classes']),calls=len(result['calls']),
                lexical_data_flows=len(result['data_flow']),unresolved=len(result['unresolved']),status=result['status']))
    inventory['graph_index']=graph_index;inventory['source_files']=dict(source.used)
    path=output/'discovery.json';path.write_text(json.dumps(inventory,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    summary=dict(profile=profile,image_digest=IMAGES[profile],architectures=len(inventory['architectures']),
        resolution_counts=inventory['counts'],graphs=graph_index,loaded_source_files=len(source.used),
        discovery_sha256=sha(path),models_loaded=False,qualification_granted=False)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--profile',choices=IMAGES,required=True)
    parser.add_argument('--architecture',nargs='*',default=[]);parser.add_argument('--config',action='append',default=[])
    parser.add_argument('--output',required=True);parser.add_argument('--class-budget',type=int,default=96)
    parser.add_argument('--registration-module',action='append',default=[])
    args=parser.parse_args();run(args.profile,args.architecture,args.config,args.output,args.class_budget,args.registration_module)
