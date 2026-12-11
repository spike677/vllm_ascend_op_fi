"""Keep first-attempt prediction accuracy separate from subsequent repair results."""
import argparse,datetime,hashlib,json
from pathlib import Path
from score_v3_prospective import score

def summarize(prediction,observations):
    history={};keys=set()
    for row in observations:
        key=(row['window'],row['internal_name'])
        assert key not in keys,'DUPLICATE_WINDOW_OBSERVATION'
        keys.add(key)
        stamp=datetime.datetime.fromisoformat(row['window_started_at'])
        assert stamp.tzinfo is not None,'WINDOW_TIMESTAMP_TIMEZONE_REQUIRED'
        # Validate every attempt, including an unsuccessful or unresolved one.
        score(prediction,[row])
        history.setdefault(row['internal_name'],[]).append((stamp,row))
    first=[];latest=[];records={}
    for name,attempts in history.items():
        attempts.sort(key=lambda x:x[0])
        assert len({x[0] for x in attempts})==len(attempts),'AMBIGUOUS_ATTEMPT_ORDER'
        first.append(attempts[0][1]);latest.append(attempts[-1][1]);records[name]=[x[1] for x in attempts]
    return dict(first_attempt=score(prediction,first),latest_reviewed_attempt=score(prediction,latest),
                history=records,selection='chronological; never choose the most favorable outcome',
                qualification_granted=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('prediction');p.add_argument('output');p.add_argument('observations',nargs='+');a=p.parse_args()
    rows=[]
    for f in a.observations:rows.extend(json.loads(Path(f).read_bytes()))
    result=summarize(json.loads(Path(a.prediction).read_bytes()),rows)
    result['input_sha256']={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in [a.prediction]+a.observations}
    Path(a.output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:{n:v[n] for n in ('counts','same_granularity_agreement','decision_coverage','observed_coverage')} for k,v in result.items() if k in ('first_attempt','latest_reviewed_attempt')}))
