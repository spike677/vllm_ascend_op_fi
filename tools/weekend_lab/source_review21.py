"""Join human-reviewed findings with immutable sources and deployment-bound receipts.

No scanner, keyword match or mode assigns a verdict. Treat the two TSV/Markdown
reviews as the authority for exactly the cases they discuss.
"""
import csv
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
O = ROOT/'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214'
U = O/'service20'
LEVELS = ('原机理一致','部分机理一致','效果代理','证据不足')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def pack(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, indent=2)+'\n').encode()


def members(items):
    out = {}
    for r in items:
        rank = r['rank']
        require(type(rank) is int or (isinstance(rank,str) and rank.isdecimal()),'RANK_TYPE')
        key = int(rank)
        require(key not in out and key >= 0, 'RANK_DUPLICATE')
        out[key] = r
    return out


def group_identity(doc):
    """Bind evidence to one actual group. Do not infer TP from process count."""
    profiles = members(doc['profiles'])
    workers = members(doc['workers'])
    require(profiles and profiles.keys()==workers.keys(),'INCOMPLETE_GROUP')
    first = next(iter(profiles.values()))
    tp = first['tp']
    require(len(tp)==len(profiles) and set(tp)==set(profiles),'TP_MEMBERS')
    for rank,p in profiles.items():
        require(p==dict(first,rank=rank),'PROFILE_DRIFT')
        require(workers[rank]['loaded'] and workers[rank]['location']=='site-packages','NOT_INSTALLED')
    if first['ep'] is not None:
        require(len(first['ep'])==len(tp) and set(first['ep'])==set(tp),'EP_MEMBERS')
    require(len({w['boot_sha256'] for w in workers.values()})==len(workers),'STALE_BOOT')
    identity = dict(image=doc['device']['image'],model=doc['model'],wheel=doc['build']['sha256'],
                    installation=doc['installed'],profiles=[profiles[i] for i in tp])
    require(all(identity.values()),'MISSING_DEPLOYMENT')
    return dict(deployment_sha256=sha(pack(identity)),group_sha256=sha(pack([workers[i] for i in tp])),
                deployment=identity,archive=doc['archive'],ranks=tp)


def validate_routes(doc, group):
    require(group==group_identity(doc),'WRONG_DEPLOYMENT')
    used=set()
    for step in doc['validated']:
        key=(step['public'],step['mode'])
        require(key not in used,'DUPLICATE_ROUTE')
        used.add(key)
        ranks=members(step['ranks'])
        require(set(ranks)==set(group['ranks']),'INCOMPLETE_ROUTE')
        if step['passed']:
            require(step['consumer'] and step['audit'] and step['recovered'] and
                    all(r['idle_audit'] is True for r in ranks.values()),'NO_RECOVERY')
    return used


def notes(model):
    result={}
    source=U/('review-'+model+'.md')
    for line_no,line in enumerate(source.read_text(encoding='utf8').splitlines(),1):
        if not line.startswith('|') or not line[1:2].isdigit():
            continue
        row,level,chain,limit=line.strip('|').split('|')
        row=int(row)
        require(row not in result and level in LEVELS and chain and limit,'MANUAL_FINDING')
        result[row]=dict(level=level,source=source.name,line=line_no,chain=chain,limits=limit)
    return result


def reviewed_variants(model):
    findings={}
    with (U/'projection-review.tsv').open(encoding='utf8',newline='') as f:
        for i,r in enumerate(csv.DictReader(f,delimiter='\t'),2):
            if r['model']!=model:
                continue
            key=(int(r['row']),r['public'])
            require(key not in findings and r['level'] in LEVELS,'VARIANT_REVIEW')
            findings[key]=dict(r,source='projection-review.tsv',line=i)
    return findings


def associate(model,rows):
    extra=notes(model)
    variants=reviewed_variants(model)
    reviewed=set()
    raw=read(O/f'active41-{model}.json')['rows']
    base=read(O/f'upgrade19/{model}-baseline.json')
    contract=read(O.parent/'fault-contracts-41.json')['contracts']
    refs={n.name:sha(n.read_bytes()) for n in
          (U/f'review-{model}.md',U/'projection-review.tsv',U/'projection-review.md',
           U/'source-index21.json',U/'dispatch-source43.json',U/'source-review21.md',O/f'active41-{model}.json',
           O/f'upgrade19/{model}-baseline.json',O.parent/'fault-contracts-41.json',
           O.parent/'fault-contracts-41.source.json')}
    require([r['row'] for r in rows]==list(range(1,42)),'MATRIX_ORDER')
    require(sha((O/'field18'/base['name']).read_bytes())==base['sha256'],'LEGACY_ARTIFACT')
    for r,item,c,b in zip(rows,raw,contract,base['rows'],strict=True):
        i=r['row']
        require(i==c['row']==item['row']==b['row'] and r['original']==b['original'],'ORIGINAL')
        require(r['development_injection']==item['injection_proven'] and
                r['development_recovery']==item['recovery_proven'],'HISTORICAL_FACT')
        product={}
        for v in r['product']:
            key=(i,v['public'])
            if not v['reuse']:
                require(key not in variants,'MISSING_SPECIALIZED_EVIDENCE')
                continue
            spec=variants[key]
            require(all(spec[k]==v['mechanism'][k] for k in ('level','basis','counterexample','followup')),
                    'MANUAL_EVIDENCE_MISMATCH')
            require(v['mechanism']['review_sha256']==refs['projection-review.tsv'],'STALE_REVIEW')
            product[v['public']]=spec
            reviewed.add(key)
        require((i in extra)!=bool(product),'MISSING_OR_DUPLICATE_ROW_REVIEW')
        if product:
            levels={h['level'] for h in product.values()}
            require(len(levels)==1,'VARIANTS_REQUIRE_SEPARATE_ROW_JUDGMENT')
            conclusion=dict(level=next(iter(levels)),variants=product,source='projection-review.tsv')
        else:
            conclusion=extra.pop(i)
        evidence={}
        for n in item['evidence']:
            path=(O/n).resolve()
            require(path.is_relative_to(O.resolve()) or path==(O.parent/'fault-contracts-41.json').resolve(),'EVIDENCE_LOCATION')
            evidence[n]=sha(path.read_bytes())
        r['review21']=dict(**conclusion,development_effect=item['effect_summary'],
                            receipt_hashes=evidence,contract_excerpt=c['reference_excerpt'],
                            contract_location=f'fault-contracts-41.json#/contracts/{i-1}',
                            reference_status=c['reference_status'],historical_reproduction=False,
                            field_confirmed=False,qualification_granted=False)
    require(not extra and reviewed==set(variants),'ORPHAN_REVIEW')
    counts=Counter(r['review21']['level'] for r in rows)
    return dict(inputs=refs,counts=dict(counts),legacy_zip=base['sha256'],
                reviewed_rows=len(rows),reviewed_projection_variants=len(variants))


def add_to_tables():
    for m in ('q4','v41'):
        dst=U/(m+'-41.json')
        data=read(dst)
        summary=associate(m,data['rows'])
        data['source_review21']=summary
        md=dst.with_suffix('.md')
        heading='## 逐行源码复核'
        before=md.read_text(encoding='utf8').partition(heading)[0].rstrip()
        body=[before,'',heading,'',
              '上表保留旧包口径。本表的注入、效果和恢复取自各自的开发原件。机理按[首批专项](projection-review.md)与[其余行逐项分析](review-'+m+'.md)复核。'
              '同一行的不同版本不共用一次验证。未验证项保留原库行号，现场均待核。','',
              '|行|开发注入|复核机理|开发效果|开发恢复|复核依据|',
              '|---|---|---|---|---|---|']
        for r in data['rows']:
            n=r['review21']
            refs=list(n.get('variants',{}).values()) or [n]
            label='、'.join(f"[{a.get('public','分析')}]({a['source']}#L{a['line']})" for a in refs)
            body.append('|'+str(r['row'])+'|'+('已证' if r['development_injection'] else '无独立证据')+
                        '|'+n['level']+'|'+n['development_effect'].replace('|','／')+'|'+
                        ('已证' if r['development_recovery'] else '无独立证据')+'|'+label+'|')
        dst.write_bytes(pack(data))
        md.write_bytes(('\n'.join(body)+'\n').encode())
        print(m,summary['counts'])


if __name__=='__main__':
    add_to_tables()
