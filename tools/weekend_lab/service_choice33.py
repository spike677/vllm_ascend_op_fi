"""Replay terminal matched business waves, retaining text availability separately from token deltas."""
import hashlib
import json
from pathlib import Path
import tarfile
import sys

from q4_preflight19 import check, read, sha
from q4_compare19 import pack
from service_review20 import OUTPUT


def choices(raw,record):
    items=sorted(json.loads(raw)['choices'],key=lambda c:c['index'])
    check(items and all(type(c['index']) is int and c['index']==i and c['token_ids']
                        for i,c in enumerate(items)) and
          len(items)==len(record['prompts']) and
          [c['token_ids'] for c in items]==record['tokens'] and
          [c['text'] for c in items]==record['text'],'CHOICE_INDEX_OR_CONTENT')
    return items


def matched(parts,skip):
    prompts=parts[0][0]['prompts']
    check(len(parts)==3 and all(p['prompts']==prompts for p,_ in parts),'CHOICE_PROMPT')
    original,trial,restored=[choices(raw,p) for p,raw in parts]
    rows=[]
    for i,(a,b,c) in enumerate(zip(original,trial,restored,strict=True)):
        check(len(a['token_ids'])==len(b['token_ids'])==len(c['token_ids']),'CHOICE_LENGTH')
        rows.append(dict(index=i,prompt=sha(pack(prompts[i])),length=len(a['token_ids']),
                         text_changed=None if skip else a['text']!=b['text'],
                         off_text_changed=None if skip else a['text']!=c['text'],
                         token_changed=a['token_ids']!=b['token_ids'],
                         off_token_changed=a['token_ids']!=c['token_ids']))
    return rows


def replay(tag):
    info=read(OUTPUT/(tag+'-review.json'))
    base=Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    with (base/'evidence.tar.gz').open('rb') as stream:
        check(hashlib.file_digest(stream,'sha256').hexdigest()==info['archive'],'CHOICE_SHA')
    files={}
    with tarfile.open(base/'evidence.tar.gz','r|gz') as src:
        for member in src:
            name=member.name
            if member.isfile() and name.startswith('device/') and name.endswith(('.raw','.json')):
                check(name not in files,'CHOICE_DUPLICATE')
                files[name]=src.extractfile(member).read()
    argv=json.loads(files['device/identity.json'])['entry']
    check(argv==info['native_preflight']['launch'],'CHOICE_LAUNCH')
    skip='--skip-tokenizer-init' in argv
    records=[]
    for item in info['validated']:
        folder='device/attempt-0/'+item['primitive']+'-'+item['mode']+'/'
        def take(k):
            return json.loads(files[folder+k+'.json']),files[folder+k+'.raw']
        waves=sorted(int(f[len(folder+'work-'):-4]) for f in files
                     if f.startswith(folder+'work-') and f.endswith('.raw'))
        check(waves and waves==list(range(len(waves))),'CHOICE_WAVES')
        labels=['base','work-'+str(waves[-1]),'restored']
        parts=[take(k) for k in labels]
        rows=matched(parts,skip)
        check(item['changed_tokens']==any(r['token_changed'] for r in rows) and
              item['off_token_difference']==any(r['off_token_changed'] for r in rows) and
              (skip or item['changed_text']==any(r['text_changed'] for r in rows)),'CHOICE_REVIEW')
        records.append(dict(public=item['public'],mode=item['mode'],rows=rows,
                            raw_sha256={k:sha(p[1]) for k,p in zip(labels,parts,strict=True)}))
    return dict(archive=info['archive'],wheel=info['build']['sha256'],text_available=not skip,
                measured=info['listener']['measure'],records=records,qualification_granted=False)


if __name__=='__main__':
    for tag in sys.argv[1:]:
        out=replay(tag)
        rows=[r for x in out['records'] for r in x['rows']]
        check(rows,'EMPTY_CHOICE_AUDIT')
        print(tag,len(rows),len(set(r['prompt'] for r in rows)),out['text_available'],
              sum(r['token_changed'] for r in rows),sum(r['off_token_changed'] for r in rows))
        (OUTPUT/(tag+'-choices.json')).write_bytes(pack(out))
