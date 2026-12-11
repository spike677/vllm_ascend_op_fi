"""Join closed-window reviews to frozen prospective rows without catalogue scoring."""
import argparse,hashlib,json
from pathlib import Path
from p3_live_checks import actual_members,audit_members

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_bytes())

def outcome(review):
    if review['status']=='PASSED':return 'PASSED'
    if review['status']=='REFUSED':
        if review.get('unchanged_before_arm') is True:return 'REFUSED_BEFORE_ARM'
        if review.get('recovery_independently_proven') is True:return 'FAILED'
    if review['status']=='IN_PROCESS_RECOVERY_FAILED_SERVICE_REBUILT':return 'FAILED'
    return 'UNRESOLVED'

def collect(root,review_path,prediction_path):
    root=Path(root);review_path=Path(review_path);prediction_path=Path(prediction_path)
    state=read(root/'state.json');review=read(review_path);prediction=read(prediction_path)
    assert state['window_closed'] and state['isolation_removed'],'WINDOW_NOT_CLOSED'
    assert review['source_manifest_sha256']==state['source_manifest_sha256'],'REVIEW_SOURCE_IDENTITY'
    for name,digest in read(root/'SHA256SUMS.json').items():
        path=(root/name).resolve()
        assert path.is_relative_to(root.resolve()) and sha(path)==digest,'ORIGINAL_CHANGED:'+name
    images=[v for v in read(root/'launch.json') if isinstance(v,str) and v.startswith('sha256:') and len(v)==71]
    assert len(images)==1,'EXACT_LAUNCH_IMAGE_REQUIRED'
    model=read(root/'model-selection.json')
    assert prediction['status']=='FROZEN_PROSPECTIVE_V3','PREDICTION_NOT_FROZEN'
    assert state['model']==model['model']==prediction['model'] and state['profile']==prediction['image'],'ENVIRONMENT_JOIN'
    assert model['config_sha256']==prediction['identity']['model_config_sha256'],'MODEL_CONFIG_CHANGED'
    assert model['prediction_sha256_by_image'][state['profile']]==sha(prediction_path),'PREDICTION_CHANGED_AFTER_LAUNCH'
    assert model['frozen_prediction_commit'],'FREEZE_COMMIT_MISSING'
    expected={r['internal_name'] for r in prediction['rows']};observations=[]
    for item in review.get('roles',{}).get('results',[]):
        internal=item['internal_name'];assert internal in expected,'UNPREDICTED_ROW'
        folder=root/'p3-role-trials';receipt=folder/(internal+'.json')
        assert sha(receipt)==item['receipt_sha256'],'REVIEW_RECEIPT_CHANGED'
        group=folder/(internal+'-workers.json')
        members=actual_members(read(group if group.exists() else root/'actual-workers.json'))
        audit_members(read(folder/(internal+'-audit.json')),members)
        status=outcome(item)
        observations.append(dict(internal_name=internal,model=prediction['model'],image=prediction['image'],
            model_config_sha256=model['config_sha256'],image_digest=images[0],status=status,reviewed=True,
            receipt_sha256=item['receipt_sha256'],review_sha256=sha(review_path),
            source_manifest_sha256=state['source_manifest_sha256'],window=review['window'],
            window_started_at=state['started_at'],
            all_workers_proven=True,injection_proven=status=='PASSED',recovery_proven=status=='PASSED',
            unchanged_before_arm=item.get('unchanged_before_arm') is True,
            cause='not_yet_attributed',code=item.get('code')))
    for item in review.get('not_passed',[]):
        internal=item['internal_name'];assert internal in expected,'UNPREDICTED_ROW'
        receipt=root/'p3-role-trials'/(internal+'.json');raw=read(receipt)
        assert sha(receipt)==item['receipt_sha256'],'REVIEW_RECEIPT_CHANGED'
        assert item['status']=='NOT_PASSED' and raw.get('exit_code')==item['exit_code']!=0 and raw.get('code')==item.get('code'),'UNFINISHED_RECEIPT_CHANGED'
        observations.append(dict(internal_name=internal,model=prediction['model'],image=prediction['image'],
            model_config_sha256=model['config_sha256'],image_digest=images[0],status='UNRESOLVED',reviewed=True,
            receipt_sha256=item['receipt_sha256'],review_sha256=sha(review_path),
            source_manifest_sha256=state['source_manifest_sha256'],window=review['window'],window_started_at=state['started_at'],
            all_workers_proven=False,injection_proven=False,recovery_proven=False,unchanged_before_arm=False,
            cause='not_yet_attributed',code=item.get('code'),window_first_error=review.get('first_error')))
    assert len({x['internal_name'] for x in observations})==len(observations),'DUPLICATE_REVIEW_ROW'
    return observations

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('review');p.add_argument('prediction');p.add_argument('output');a=p.parse_args()
    rows=collect(a.root,a.review,a.prediction)
    Path(a.output).write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(observations=len(rows),output=a.output,sha256=sha(a.output))))
