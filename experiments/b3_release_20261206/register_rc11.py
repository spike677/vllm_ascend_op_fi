"""Create the authorized L3 data registration from complete sealed reviews."""
import argparse,hashlib,json,pathlib
from datetime import datetime,timezone
from build_rc11 import SOURCE,COMMIT,check_candidate,load,need,sha,write
from verify_rc11_archives import verify


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def summarize(record,mapping,window,manifest):
    need(record['status']=='REVIEW_PASSED' and record['source_manifest_sha256']==SOURCE,'ITEM_REVIEW')
    need(record['public_name']==mapping['public_name'] and digest(record)==mapping['review_sha256'],'ITEM_BINDING')
    need(record['mode']=='acceptance' and record['members']==[0,1],'MODE_GROUP')
    need(record['changed_request_sets']>0 and record['originals']['manifest_sha256']==manifest,'EFFECT_OR_ORIGINAL')
    owners=set();ranks={0:[],1:[]};timings={'inject':[],'clean':[]}
    for cycle in record['cycles']:
        need({v['rank'] for v in cycle['ranks']}=={0,1} and len(cycle['ranks'])==2,'CYCLE_RANKS')
        need({e['tokens'] for e in cycle['effects']}=={4,8} and all(e['full_logits_restored'] for e in cycle['effects']),'CYCLE_RECOVERY')
        for r in cycle['ranks']:
            t=r['trace'];identity=t['identity'];counts=t['counts']
            need(t['status']=='TRACE_VERIFIED','TRACE')
            need(all(identity[k]==r[k] for k in ('rank','owner','generation','recipe_sha256')),'TRACE_IDENTITY')
            need(counts['failed']==0 and counts['applied']==counts['consumed']==counts['restored'],'TRACE_COUNTS')
            need(r['recipe_sha256'] in {m['recipe_sha256'] for m in mapping['internal']},'RECIPE')
            owners.add(r['owner']);ranks[r['rank']].append(dict(question=cycle['question'],owner=r['owner'],
                generation=r['generation'],boot_id=r['boot_id'],recipe_sha256=r['recipe_sha256'],targets=r['targets'],
                counts=counts,trace_sha256=t['sha256'],semantic_checks=len(r['semantic_checks'])))
        for name in timings:timings[name].append(cycle[name+'_seconds'])
    need(len(owners)>1 and len(record['cycles'])==(2 if record['profile']=='b8' else 8),'OWNER_COVERAGE')
    return dict(public_name=record['public_name'],status='REGISTERED',mode='acceptance',profile=record['profile'],
        internal=mapping['internal'],model_manifest_sha256=record['model_manifest_sha256'],expected_ranks=[0,1],
        tested_generation_tokens=[4,8],tested_questions=8,tested_batch_size=8 if record['profile']=='b8' else 1,
        range_policy='Only the exact requests and deployment sealed in the linked originals; no interpolation.',
        changed_request_sets=record['changed_request_sets'],total_fault_requests=record['total_requests'],
        owner_count=len(owners),ranks=ranks,timings_seconds=timings,review_sha256=digest(record),
        originals=dict(window=window,manifest_sha256=manifest,negative_controls_sha256=record['originals']['negative_sha256']),
        restoration='Full logits and returned answers equal the corresponding baseline; both ranks agree; audit zero.',
        runtime_admission_changed=False)


def register(stage):
    stage=pathlib.Path(stage);check_candidate(stage)
    bundle=load(stage/'checks/registration-bundle.json');index=load(stage/'checks/originals-index.json')
    need(bundle['status']=='READY_FOR_REGISTRATION_DECISION' and bundle['source_manifest_sha256']==SOURCE,'BUNDLE')
    need(bundle['public_count']==65 and bundle['internal_count']==67 and bundle['mapping_checked_against_packaged_recipes'],'MAPPING')
    mapping={v['public_name']:v for v in bundle['entries']};need(len(mapping)==65,'PUBLIC_SET')
    need(sum(len(v['internal']) for v in mapping.values())==67,'INTERNAL_SET')
    need(index['status']=='ALL_ORIGINALS_VERIFIED' and {r['window'] for r in index['records']}=={'a06','a08','a09','a10','a11','a12','a13'},'ORIGINAL_SET')
    daily=load(stage/'checks/a08-daily-review.json')
    need(digest(daily)==bundle['daily_review_sha256'] and daily['status']=='ALL_30_DAILY_BITWISE_EQUAL','DAILY_BINDING')
    need(len(daily['records'])==30 and all(v['full_logits_compared'] and not v['normalization_used'] for v in daily['records']),'DAILY_SCOPE')
    negatives=load(stage/'checks/a09-negative-controls.json')
    need(negatives['status']=='PASSED' and negatives['source_manifest_sha256']==SOURCE,'NEGATIVES')
    need(len(negatives['checks'])==10,'NEGATIVE_COUNT')
    entries=[];seen=set();windows={pathlib.PurePosixPath(v['window']).name:v for v in bundle['windows']}
    resolutions=bundle.get('deferred_resolution',[])
    need(len(resolutions)==2 and {v['public_name'] for v in resolutions}=={'matmul.accumulation_range','kv.misdirect.cross_block'},'DEFERRED_RESOLUTION_SET')
    need(all(v['full_recollection'] is True and pathlib.PurePosixPath(v['failed_window']).name=='a11' and
             pathlib.PurePosixPath(v['replacement_window']).name=='a13' for v in resolutions),'DEFERRED_FULL_RECOLLECTION')
    for a in index['records']:
        verify(stage/'originals'/(a['window']+'-originals.tar.gz'),a)
        if a['window'] in ('a06','a08'):continue
        p=stage/'checks'/(a['window']+'-registration-review.json');w=load(p)
        need(sha(p)==a['review_sha256'] and digest(w)==windows[a['window']]['review_sha256'],'WINDOW_REVIEW_BINDING')
        need(w['status']=='WINDOW_REVIEW_PASSED' and w['source_manifest_sha256']==SOURCE,'WINDOW_REVIEW')
        need(w['original_manifest_sha256']==a['original_manifest_sha256']==windows[a['window']]['original_manifest_sha256'],'WINDOW_ORIGINAL')
        need(w['environment']==bundle['environment'] and w['deployment']==bundle['deployment'],'ENVIRONMENT_DRIFT')
        for r in w['records']:
            name=r['public_name'];need(name in mapping and name not in seen,'DUPLICATE_OR_FOREIGN_ITEM');seen.add(name)
            need(r['originals']['negative_sha256']==sha(stage/'checks/a09-negative-controls.json'),'NEGATIVE_BINDING')
            entries.append(summarize(r,mapping[name],a['window'],a['original_manifest_sha256']))
    need(seen==set(mapping),'INCOMPLETE')
    return dict(schema='dcat.b3.l3.registration.v1',status='L3_REGISTRATION_APPROVED',
        reviewed_at=datetime.now(timezone.utc).isoformat(),reviewer='Codex original-evidence review under the authorized c23 L3 task',
        source_commit=COMMIT,source_manifest_sha256=SOURCE,review_bundle_sha256=sha(stage/'checks/registration-bundle.json'),
        environment=bundle['environment']['identity'],environment_sha256=bundle['environment']['identity_sha256'],
        deployment=bundle['deployment'],negative_controls=negatives,public_count=65,internal_count=67,
        runtime_admission_changed=False,c22_qualification_migrated=False,latest_switched=False,deferred_resolution=resolutions,
        scope='Exact A2 / 0.26 / Qwen3.8 / TP2 acceptance combination and sealed request suite.',entries=entries)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage');a=p.parse_args();out=pathlib.Path(a.stage)/'checks/registration-decision.json'
    need(not out.exists(),'DECISION_EXISTS');value=register(a.stage);write(out,value)
    print(json.dumps(dict(status=value['status'],registered=len(value['entries']),sha256=sha(out),source_manifest_sha256=SOURCE)))
