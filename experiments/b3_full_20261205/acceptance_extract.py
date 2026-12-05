"""Bind extracted proof pages to the completed enable, never infer identity."""
from trace_review import require
from trace_collect import collect


def extract(enabled,*,members,rpc,save):
    rows=enabled.get('ranks',[])
    require(enabled.get('exit_code')==0 and enabled.get('mode')=='acceptance','MODE')
    require(isinstance(rows,list) and len(rows)==len(members) and
        all(isinstance(r,dict) and type(r.get('rank')) is int and r.get('ok') is True for r in rows) and
        {r['rank'] for r in rows}==set(members),'GROUP_RANKS')
    identities={};recipes=[]
    for row in rows:
        value=row['value'];summary=value.get('acceptance_trace')
        identity={key:value.get(key) for key in ('mode','owner','generation','recipe_sha256')};identity['rank']=row['rank']
        require(identity['mode']=='acceptance' and isinstance(identity['owner'],str) and bool(identity['owner']) and
            type(identity['generation']) is int and identity['generation']>0,'IDENTITY')
        require(isinstance(summary,dict) and summary.get('identity')==identity,'IDENTITY')
        contract=row.get('contract',{})
        require(contract.get('mode')=='acceptance' and contract.get('recipe_sha256')==identity['recipe_sha256'] and
            isinstance(contract.get('boot_id'),str) and bool(contract['boot_id']),'CONTROL_IDENTITY')
        identities[row['rank']]=identity;recipes.append(value['recipe'])
    require(all(recipe==recipes[0] for recipe in recipes),'GROUP_DIVERGED')
    legal_writer=recipes[0].get('kind')=='kv' and recipes[0].get('handler')=='misdirect'
    return collect(rpc,save,expected_identities=identities,allow_legal_writer=legal_writer)
