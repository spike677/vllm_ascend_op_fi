"""Join the reviewed DP2 notes and both service catalogues without granting coverage."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def reconcile(model, inventory, old, new, wheel, notes):
    rows=inventory['rows']
    require([r['row'] for r in rows]==list(range(1,42)), 'INCOMPLETE_MATRIX')
    seen=set()
    result=[]
    for row in rows:
        variants=[]
        for entry in row['entries']:
            name=entry['name']
            require(name not in seen,'DUPLICATE_NAME')
            seen.add(name)
            previous,current=old[name],new[name]
            profile=current['profiles'][model]
            require(current['implementation']==wheel and previous['semantic']==current['semantic']
                    and previous['profiles'][model]==profile,'REVIEW_CHANGED_CONTRACT')
            contract=profile.get('contract',current['semantic'])
            require((entry['recipe'],row['row'],entry['version'],entry['consumer_required'],entry['adapter'])
                    == (contract['name'],contract['row'],contract['semantic_version'],
                        profile.get('role_reader',contract['consumer']),
                        profile.get('version',contract['adapter_version'])), 'MAPPING_DRIFT')
            note=notes.get(name)
            if note:
                require(row['row']==int(note['库行']) and note['模型']==model,'NOTE_DRIFT')
                detail=dict(review=note['模型复核'],check=note['关键判据'],area=note['首要工作'])
            else:
                require(contract['role']=='image_patches','MISSING_REVIEW')
                discovery=entry['visual_discovery']
                detail=dict(area='视觉',prior_operations=discovery['operations'],
                            prior_matched=discovery['matched'],requires_image=True,
                            observed_calls=False)
            variants.append(dict(name=name,version=entry['version'],recipe=entry['recipe'],
                           adapter=entry['adapter'],reader=entry['consumer_required'],
                           previous_windows=entry['historical_windows'],review=detail,
                           new_deployment_consumption=False))
        result.append(dict(row=row['row'],reviewed_rule=row['active_rule'],variants=variants))
    require(notes.keys() <= seen and seen=={n for n,v in new.items() if 'semantic' in v}, 'SCOPE')
    return dict(rows=result,variant_count=len(seen),prior_notes=len(notes),
                distinct_rows_with_variants=sum(bool(r['variants']) for r in result),
                control_enabled=False,qualified=False,actual_routing_proven=False)


def development_rows(matrix, notes, contracts):
    """Join a human TP1 review with the installed catalogue, never infer applicability."""
    require([r['row'] for r in matrix]==list(range(1,42)), 'INCOMPLETE_MATRIX')
    reviewed={row['变体']:row for row in notes}
    require(len(reviewed)==len(notes), 'DUPLICATE_REVIEW')
    seen=set()
    result=[]
    for row in matrix:
        variants=[]
        for v in row['variants']:
            name,recipe=v['name'],v['recipe']
            require(name in reviewed and recipe in contracts and recipe not in seen,'REVIEW_SCOPE')
            seen.add(recipe)
            note=reviewed.pop(name)
            contract=contracts[recipe]
            require((int(note['库行']),note['适配器'],note['声明读者，待实测']) ==
                    (row['row'],v['adapter'],v['reader']), 'NOTE_DRIFT')
            require((row['row'],recipe,v['version'],v['adapter'],v['reader']) ==
                    (contract['row'],contract['name'],contract['semantic_version'],
                     contract['adapter_version'],contract['consumer']), 'MAPPING_DRIFT')
            variants.append(dict(name=name,**{k:v[k] for k in ('recipe','version','adapter','reader')},
                                 review=note['TP1复核分类'],checks=note['本轮复核重点'],
                                 execution_proven=False))
        result.append(dict(row=row['row'],variants=variants,reviewed_rule=row['reviewed_rule']))
    require(not reviewed and seen==set(contracts), 'UNREVIEWED_VARIANT')
    return result


def summarize(folder, notes_file, *, build='dev44'):
    require(build.startswith('dev') and build[3:].isascii() and build[3:].isdigit(),
            'INVALID_BUILD')
    checks={}
    def read(file):
        raw=file.read_bytes()
        checks[file.name]=sha256(raw).hexdigest()
        return raw
    def load(name):
        return json.loads(read(folder/name))
    notes=list(csv.DictReader(read(notes_file).decode('utf-8-sig').splitlines()))
    prior=load('field-readiness43.json')
    old=load('catalogue-dev43.json')['public']
    catalogue=load(f'catalogue-{build}.json')
    new=catalogue['public']
    wheel=load(f'build-{build}.json')['sha256']
    require(catalogue['build']==wheel,'BUILD_MISMATCH')
    require(all(x['implementation']==prior['artifact'] for x in old.values() if 'semantic' in x),
            'OLD_IDENTITY')
    models={}
    for model in ('q4','v41'):
        matches={r['开发名称']:r for r in notes if r['模型']==model}
        models[model]=reconcile(model,prior['models'][model],old,new,wheel,matches)
    require(sum(m['prior_notes'] for m in models.values())==len(notes),'DUPLICATE_OR_UNKNOWN_MODEL')
    return dict(models=models,inputs=checks,old_wheel=prior['artifact'],wheel=wheel,
                catalogue_only=True, execution_or_abi_equivalence_proven=False,qualification_granted=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('records',type=Path)
    p.add_argument('notes',type=Path)
    p.add_argument('--build',default='dev44')
    args=p.parse_args()
    result=summarize(args.records,args.notes,build=args.build)
    print(json.dumps(result,sort_keys=True,indent=2,ensure_ascii=False))
