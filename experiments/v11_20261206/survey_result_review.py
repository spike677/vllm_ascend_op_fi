"""Independent gates for the dedicated Qwen/V2 readonly survey response."""
import hashlib,json


def require(ok,reason):
    if not ok:raise ValueError('SURVEY_REVIEW_'+reason)


def digest(data):return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def review(response,*,expected_recipes,require_c22_equivalent=True):
    require(response.get('status')=='READONLY_COMPLETE' and response.get('qualified') is False,'GROUP')
    rows=response.get('ranks',[]);require(len(rows)==2 and {r.get('rank') for r in rows}=={0,1},'RANK_SET')
    reasons={};checks=[]
    for row in rows:
        actual=dict(row);sha=actual.pop('sha256',None);require(sha==digest(actual),'DOCUMENT_SHA')
        require(row.get('members')==[0,1] and row.get('readonly_verified') is True,'READONLY')
        require(row.get('permit_installed') is False and row.get('fault_binding_installed') is False and row.get('qualified') is False,'MUTATION_OR_QUALIFICATION')
        entries=row.get('recipes',{});require(set(entries)==set(expected_recipes),'RECIPE_SET')
        comparison=row.get('c22_target_comparison',{})
        require(comparison.get('internal_recipes')==67,'INTERNAL_67_REQUIRED')
        if require_c22_equivalent:
            require(comparison.get('status')=='MATCHED' and set(comparison.get('recipes',{}))==set(expected_recipes),'C22_TARGET_COMPARISON')
            require(all(v.get('matched') is True and v.get('same_live_objects') is True for v in comparison['recipes'].values()),'LIVE_OBJECT_COMPARISON')
        reasons[row['rank']]={n:v['catalogue'].get('reason') for n,v in entries.items() if not v['catalogue'].get('supported')}
        checks.append(dict(rank=row['rank'],readonly=True,recipes=len(entries),supported=len(entries)-len(reasons[row['rank']]),c22_equal=comparison.get('status')=='MATCHED',sha256=sha))
    return dict(status='READONLY_REVIEWED',ranks=checks,not_applicable=reasons,actual_consumers_proven=False,qualification_granted=False)
