"""Publish a closed window's independent review into prospective score history."""
import datetime,hashlib,json,shutil,sys
from pathlib import Path
from collect_v3_observations import collect
from score_v3_history import summarize
from score_legacy_predictions import score as legacy_score
from render_weekend_scores import main as render
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(window):
    assert window.startswith('w') and window[1:].isdigit()
    base=ROOT/'.codex-tmp/p3-live-20261210'/window;original=base/'originals'/window
    state=read(original/'state.json');model,image=state['model'],state['profile']
    assert model in ('v2lite','glm') and image in ('026','qwen4')
    review=base/'independent-review.json';assert read(review)['window']==window
    prediction=P.parent/'composition-predictions-v3-20261212'/f'{model}-{image}.json'
    destination=P/f'{window}-independent-review.json';shutil.copyfile(review,destination)
    rows=collect(original,destination,prediction)
    output=P/f'{window}-v3-observations.json'
    if output.exists():
        previous={x['internal_name']:x for x in read(output)}
        for x in rows:
            old=previous.get(x['internal_name'])
            if old and old.get('receipt_sha256')==x['receipt_sha256'] and old.get('review_sha256')==x['review_sha256']:
                for key in ('cause','attribution'):
                    if key in old:x[key]=old[key]
    write(output,rows)
    histories=[];inputs=[prediction]
    for f in sorted(P.glob('w*-v3-observations.json')):
        values=read(f)
        selected=[x for x in values if x['model']==model and x['image']==image]
        if selected:histories.extend(selected);inputs.append(f)
    frozen=read(prediction);result=summarize(frozen,histories)
    result['input_sha256']={str(f.relative_to(ROOT)):sha(f) for f in inputs}
    write(P/f'{model}-{image}-v3-score.json',result)
    legacy={}
    for version in ('v1','v2'):
        files=list((P.parent/f'composition-predictions-{version}-20261211').glob(f'{model}-{image}-*.json'))
        if not files:
            legacy[version]='NO_FROZEN_PREDICTION';continue
        assert len(files)==1,'AMBIGUOUS_LEGACY_PREDICTION'
        scored=legacy_score(read(files[0]),frozen,histories)
        scored['input_sha256']={str(f.relative_to(ROOT)):sha(f) for f in [*files,*inputs]}
        write(P/f'{model}-{image}-{version}-score.json',scored);legacy[version]='SCORED'
    counts={k:sum(x['status']==k for x in rows) for k in ('PASSED','FAILED','REFUSED_BEFORE_ARM','UNRESOLVED')}
    progress=read(P/'state.json');record=progress.setdefault(window,{})
    record.update(status='PASSED_INDEPENDENT_REVIEW' if rows and counts['PASSED']==len(rows) else 'INDEPENDENTLY_REVIEWED',
        model=model,profile=image,closed=True,local_isolation_removed=True,elapsed_seconds=state['elapsed_seconds'],counts=counts)
    progress['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    write(P/'state.json',progress);render()
    print(json.dumps(dict(window=window,counts=counts,latest_score=result['latest_reviewed_attempt']['counts'],legacy=legacy)))
if __name__=='__main__':main(sys.argv[1])
