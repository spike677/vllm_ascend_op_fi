"""Pure geometry, recipe and vocabulary wave checks."""
import re

NAME='b3.row12.vocabulary_collapse'
TOKENS=[10,11,12]
READER='torch.nn.functional.linear'
SOURCES=('a3fba847ce0c1dd5f4704d126b9fd71876a00c268a77e97a90b4a9a46bde3958',
         'ebd0997d30394c65811621c2d80ccb346746569eefd86fa648a1f44d1ff0d16d')


def require(test,reason):
    if not test:
        raise ValueError(reason)


def digest(value):
    return isinstance(value,str) and bool(re.fullmatch('[a-f0-9]{64}',value))


def dimensions(micro):
    return (129280,5120) if micro else (248320,2048)


def partition(p, rank, micro):
    size,_=dimensions(micro)
    rows=size//2
    expected={part+'_'+edge+'_index':(size if part in ('added_vocab','padded_added_vocab') else (rank+offset)*rows)
              for part in ('org_vocab','added_vocab','padded_org_vocab','padded_added_vocab')
              for offset,edge in enumerate(('start','end'))}
    require(p==dict(rank=rank,members=[0,1],local_rank=rank,tp_size=2,org_vocab_size=size,vocab_size=size,
                    org_vocab_size_padded=size,vocab_size_padded=size,weight_rows=rows,shard=expected),
            'VOCAB_ACTUAL_PARTITION')


def recipe_check(recipe):
    require(recipe['name']==NAME and recipe['role']=='vocabulary' and recipe['consumer']==READER
            and recipe['mode']==recipe['handler']=='vocabulary_int8' and recipe['gain']==256
            and recipe['semantic_version']=='3.0.0' and recipe['token_ids']==TOKENS
            and recipe['scope']=='language_model.lm_head','VOCAB_RECIPE')


def verify_patch(r, rank, micro):
    v=r['vocabulary']
    partition(v['partition'],rank,micro)
    require(v['member']==v['rank']==rank and v['owner']==0 and
            r['persistent_writes']==int(rank==0),'VOCAB_OWNER')
    p=v['patch']
    if rank:
        require(p is None and not r['persistent_sha256'],'VOCAB_REMOTE_WRITE')
        return
    _,width=dimensions(micro)
    require(p['gain']==256 and p['shape']==[3,width] and p['dtype']=='torch.bfloat16' and
            all(digest(p[k]) for k in ('origin','step','fault_step','codes','fault_codes',
                                       'source','reference','result')) and
            p['codes']!=p['fault_codes'] and p['step']!=p['fault_step'] and
            p['source']!=p['result']!=p['reference'] and r['persistent_sha256']==[p['result']]
            and p['equal_rows']==[[0,1],[0,2],[1,2]] and 0<p['changed_codes']<=3*width
            and 0<p['changed_elements']<=3*width,'VOCAB_PATCH')


def recovery(r, rank, micro):
    verify_patch(r,rank,micro)
    saved=r['physical_recovery']
    if rank:
        require(saved==[],'VOCAB_REMOTE_RESTORE')
    else:
        p=r['vocabulary']['patch']
        require(len(saved)==1 and saved[0]['before_sha256']==saved[0]['restored_sha256']==p['source']
                and saved[0]['bytes']==6*dimensions(micro)[1],'VOCAB_REGION_RESTORE')


def wave(reports,previous,*,micro):
    require(set(reports)==set(previous)=={0,1},'VOCAB_JOIN_GROUP')
    proof={}
    joined=None
    for i,r in reports.items():
        verify_patch(r,i,micro)
        v=r['vocabulary']
        old=previous[i]
        require(r['role']=='vocabulary' and r['reader']==READER and r['mode']=='vocabulary_int8'
                and r['gain']==256 and not r['first_failure'] and not r['rejected'] and not r['missing']
                and digest(r['membership_sha256']),'VOCAB_BINDING')
        if old:
            require(old['vocabulary']['patch']==v['patch'] and old['vocabulary']['partition']==v['partition'],
                    'VOCAB_SEAL_DRIFT')
        fields=('attempts','consumed','hits','skips','failed')
        diff={k:r['attempts'][k]-old.get('attempts',{}).get(k,0) for k in fields}
        seen=v['output_rows']-old.get('vocabulary',{}).get('output_rows',0)
        empty=r['skipped'].get('NO_OUTPUT',0)-old.get('skipped',{}).get('NO_OUTPUT',0)
        valid=diff['consumed']-empty
        remote=r['skipped'].get('REMOTE_SHARD',0)-old.get('skipped',{}).get('REMOTE_SHARD',0)
        require(v['joined']==r['steps']==r['attempts']['consumed'] and
                r['readers']==v['output_rows'] and valid>0 and seen>=valid and empty>=0
                and diff['attempts']==diff['consumed']==diff['hits']+diff['skips']
                and not diff['failed'] and diff['hits']==(0 if i else valid)
                and remote==(valid if i else 0) and diff['skips']==remote+empty,'VOCAB_CALLS')
        identity=(seen,empty,valid,r['membership_sha256'],r['batches'])
        require(joined is None or joined==identity,'VOCAB_MEMBERSHIP')
        joined=identity
        proof[i]=dict(**diff,owner=not i,output_rows=seen,valid_batches=valid)
    return dict(verified=True,by_rank=proof)
