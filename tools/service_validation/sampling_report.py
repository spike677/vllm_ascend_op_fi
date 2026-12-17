"""Audit controls with the same temperature and seed, separately from the greedy no-plugin control."""
import hashlib
import json


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def report(tag, raw, hashes, proof, review, comparison, validator):
    require(proof['guard_ended'] and proof['archive']==comparison['enabled']==review['archive']
            and proof['build']['sha256']==review['build']['sha256'] and
            not proof['qualification_granted'] and review['release']['removed'],'SAMPLER_ARCHIVE')
    cases=[]
    for row in review['validated']:
        require(row['row']==24 and row['public']==validator.PUBLIC and row['audit'] and
                row['passed'] and row['recovered'] and not row['measured_native'],'SAMPLER_BASELINE')
        root='device/attempt-0/'+row['primitive']+'-'+row['mode']+'/'
        records={}
        ids={}
        for k in ('greedy-control','random-control-0','random-control-1','base','work-3','restored'):
            file=root+k+'.json'
            require(hashlib.sha256(raw[file]).hexdigest()==hashes[file],'SAMPLER_RECEIPT')
            ids[k]=hashes[file]
            records[k]=r=json.loads(raw[file])
            require(validator.request(r,greedy=k=='greedy-control')==12 and len(r['tokens'])==3
                    and all(len(v)==4 for v in r['tokens']),'SAMPLER_OUTPUTS')
        ordered=list(records.values())
        require(all(a['ended']<=b['started'] and a['prompts']==b['prompts']
                    for a,b in zip(ordered,ordered[1:])),'SAMPLER_TIMING')
        controls=[records[k]['tokens'] for k in ('random-control-0','random-control-1','base')]
        def difference(label):
            return [i for i,v in enumerate(records[label]['tokens']) if v!=controls[-1][i]]
        outside=[i for i,x in enumerate(records['restored']['tokens'])
                 if all(x!=xs[i] for xs in controls)]
        cases.append(dict(entry=row['mode'],outside=outside,receipts=ids,
                          distinct_before=[len({tuple(tokens[i]) for tokens in controls}) for i in range(3)],
                          clean_changes=difference('restored'),on_changes=difference('work-3')))
    require(len(cases)==2 and {r['entry'] for r in cases}=={'dcat','cfe'},'SAMPLER_ENTRIES')
    return dict(tag=tag,artifact=proof['build']['sha256'],archive=proof['archive'],
                comparison=comparison,random_controls=cases,qualification_granted=False,
                scope='Greedy service comparison without plugins. Random controls on the same idle service.')
