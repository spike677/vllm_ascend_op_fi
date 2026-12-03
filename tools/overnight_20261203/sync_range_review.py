import json
from pathlib import Path
from datetime import datetime,timezone
base=Path('docs/worker_core_v1/q38_a2_full_20261201')
reviews=sorted(base.glob('night-range-window*-review-20261204.json'))
invalid_archive='47caf75451be39df207644e53cf06051c5573d67073fbd3af5ed9ee1dde29309'
invalid_tools=[dict(document=p.as_posix(),reason='SINGLE_CANARY_BATCH_BOOTSTRAP_INVALID',attempts=len(json.loads(p.read_bytes())['items'])) for p in reviews if json.loads(p.read_bytes())['archive_sha256']==invalid_archive]
items=[item for p in reviews if json.loads(p.read_bytes())['archive_sha256']!=invalid_archive for item in json.loads(p.read_bytes())['items']]
failed=[x for x in items if x['review']=='ISSUES_RECORDED']
effects=dict(interface_change_observed=sum(x.get('observed_status')=='OBSERVED' and any(v is True for v in (x.get('effects') or [])) for x in items),interface_change_not_observed=sum(x.get('observed_status')=='OBSERVED' and bool(x.get('effects')) and all(v is False for v in x['effects']) for x in items),interface_effect_unknown_or_partial=sum(x.get('observed_status')!='OBSERVED' or not x.get('effects') or any(v is None for v in x.get('effects',[])) for x in items),note='Comparison uses returned text/token/top-5 logprobs; no claim about unreturned vocabulary logits.')
summary=dict(structured_refusals=sum(x.get('observation_kind')=='STRUCTURED_REFUSAL_NO_INJECTION' for x in items),successful_execution_reviews=sum(x['review']=='OBSERVATION_REVIEWED' and x.get('observed_status')=='OBSERVED' for x in items),invalid_tool_attempts=invalid_tools,interface_effects=effects,completed_observations=len(items),reviewed_without_issues=sum(x['review']=='OBSERVATION_REVIEWED' for x in items),failed_observations=len(failed),failed_cases=[dict(mechanism=x['mechanism'],scenario=x['scenario'],source=x['source']) for x in failed],evidence=[p.as_posix() for p in reviews],qualification_granted=False,updated_at=datetime.now(timezone.utc).isoformat(),concurrency_note='Concurrent host submissions for ordinary and persistent text paths serialized by released ingress; not model-level batching.')
for root in [Path('.'),Path('../blue-q38-a2-full-20261201')]:
 p=root/'releases/yellow-handoff/p5-b1/overnight-state.json';d=json.loads(p.read_bytes());d['range_review']=summary
 t=p.with_suffix('.review.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8');t.replace(p)
print(json.dumps({k:summary[k] for k in ('completed_observations','reviewed_without_issues','failed_observations')}))
