"""Separate bounded supervisor; does not replace running window tool bytes."""
import datetime,hashlib,json,sys,time
from pathlib import Path
from rc1_survey_policy import classify


def load(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root):
    root=Path(root).resolve();plan=load(root/'plan.json')
    assert root.parent.name=='rc1-acceptance-20261206'
    while True:
        state=load(root/'window-state.json')
        if state['phase']=='WINDOW_CLOSED' or time.time()>=state['stop_new_work_epoch'] or (root/'STOP').exists():return
        if state['phase']=='AWAITING_REVIEW':
            decision=Path(state['review_decision_path']);decision.relative_to(root)
            if not decision.exists():
                index=int(decision.stem.split('-')[-1]);failed=root/f'executor-{index}-failed.json'
                assert sha(failed)==state['failure_sha256'];failure=load(failed);name=failure['item']
                assert name in {i['name'] for i in plan['items']}
                audit=load(root/f'pause-{index}-audit.json');summaries={};events=[];originals={}
                item=root/plan['output']/name.replace('.','_')
                for file in sorted(item.glob('*/acceptance-trace/raw-*.json')):
                    originals[str(file.relative_to(root))]=sha(file)
                    for row in load(file)['response']['ranks']:
                        value=row['value'];summaries[row['rank']]=value['summary']
                        events.extend(e['first_failure'] for e in value.get('events',[]) if e.get('first_failure'))
                action,reason=classify(failure,audit,plan['members'],list(summaries.values()),events)
                report=dict(action=action,reason=reason,item=name,originals=originals,
                    source_manifest_sha256=plan['source_manifest_sha256'],failure_sha256=sha(failed),
                    audit_sha256=sha(root/f'pause-{index}-audit.json'),
                    authority='owner 2026-12-06 c22 survey: clean and zero audit then continue item-local failures',
                    supervisor_sha256=sha(Path(__file__)),policy_sha256=sha(Path(__file__).with_name('rc1_survey_policy.py')),
                    updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                review=root/f'survey-policy-{index}.json'
                if not review.exists():review.write_text(json.dumps(report,indent=2)+'\n')
                if action=='CONTINUE':
                    ledger=load(root/plan['output']/'queue-state.json')
                    blocked=[n for n,v in ledger['items'].items() if v['status']!='COMPLETE']
                    value=dict(decision='continue_unaffected',scope='item',failed_item=name,
                        failure_sha256=sha(failed),blocked_names=blocked,reason=reason,
                        policy_review=str(review),policy_review_sha256=sha(review))
                    # Existing controller rechecks a fresh all-rank audit and
                    # the unchanged input/tool manifests before continuing.
                    with decision.open('x') as stream:json.dump(value,stream,indent=2)
        time.sleep(2)


if __name__=='__main__':run(sys.argv[1])
