"""Review the exact V4.1 A2 TP2 fixture. Source and transport are independent."""
import base64
import hashlib
import json
import re
import zlib

if __package__:
    from .service_trial21 import range_checks
else:
    from service_trial21 import range_checks

common = range_checks()
NAME, PUBLIC, MODE, ROLE = common.NAME, common.PUBLIC, common.MODE, common.ROLE
require, digest, count = common.require, common.digest, common.count
distribution, no_overclaim, KINDS = common.distribution, common.no_overclaim, common.KINDS
READER = 'wo_b.all_reduce'
SITE = 'language_model.model.layers.0.self_attn.wo_b'
OP = 'vllm.unquantized_gemm.default'
REDUCTION = 'vllm.all_reduce.default'
HC = '_C_ascend.npu_hc_post.default'
SOURCES = 'c721b0a9bbfc0f1342b007665acd263c3bcfb6d69033e6716717e284854b0207'
WIDTH, K = 5120, 4096


def owner(rank):
    return dict(member=rank, rank=rank, layout='row_parallel',
                columns=[K*rank, K*(rank+1)], reader_heads=[rank*32,(rank+1)*32])


def recipe_check(recipe):
    require(recipe['name']==NAME and recipe['role']==ROLE
            and recipe['handler']==recipe['mode']==MODE and recipe['scope']==SITE
            and recipe['consumer']==READER and recipe['semantic_version']=='3.0.0'
            and type(recipe['gain']) is int and recipe['gain']==1,'V41_RANGE_RECIPE')


def site_check(group, micro):
    require(micro is True and set(group)=={'0','1'},'V41_RANGE_GROUP')
    for i in (0,1):
        site = group[str(i)]
        require(site['role']==ROLE and site['site']==SITE and site['method']=='V41Range'
                and site['replica'] is None and digest(site['witness'])
                and site['ownership']==owner(i),'V41_RANGE_OWNER')
        d = site['dispatch']
        source = json.dumps(d['sources'], sort_keys=True, separators=(',', ':')).encode()
        require(hashlib.sha256(source).hexdigest()==SOURCES and d['group']==[0,1]
                and d['operator']==OP and d['reduction']==REDUCTION and d['post']==HC
                and d['consumer']==READER and d['storage_format']==2
                and d['hidden']==WIDTH and d['local_k']==K and d['global_k']==K*2
                and d['weight_backing']==2*WIDTH*K and d['groups']==8 and d['o_rank']==1024
                and d['heads']==64 and d['pattern']=='half' and d['exponent']==59,
                'V41_RANGE_DISPATCH')
        w = site['operands']['weight']
        require(w['shape']==[WIDTH,K] and w['stride']==[K,1] and w['dtype']==common.BF16,
                'V41_RANGE_WEIGHT')


def expand(proof, facts):
    """Validate bounded column samples before comparing SUM classes.

    Zero is a finite class, not proof of a zero numerical value.
    """
    n, width = facts['shape']
    require(type(n) is int and 1<=n<=2048 and width==WIDTH and digest(proof['sha256'])
            and type(proof['uniform']) is bool and isinstance(proof['values'],str)
            and len(proof['values'])<=5464,'V41_RANGE_NO_COLUMN_PROOF')
    length = (1 if proof['uniform'] else n)*width
    stream = zlib.decompressobj()
    data = stream.decompress(base64.b64decode(proof['values'],validate=True), length+1)
    require(stream.eof and not stream.unused_data and len(data)==length,
            'V41_RANGE_COLUMN_BYTES')
    raw = data*n if proof['uniform'] else data
    require(hashlib.sha256(raw).hexdigest()==proof['sha256']
            and raw.count(0)==len(raw)-facts['nonfinite']
            and all(raw.count(i)==facts[k] for i,k in
                    ((1,'positive_inf'),(2,'negative_inf'),(3,'nan'))),'V41_RANGE_COLUMN_HASH')
    return raw


def sum_classes(a,b,received):
    require(len(a)==len(b)==len(received)>0,'V41_RANGE_ROW_SHAPE')
    opposite = checked = 0
    for x,y,z in zip(a,b,received):
        if not (x or y):
            # Without finite operand values an overflow during SUM is possible.
            continue
        opposite += int((x,y) in ((1,2),(2,1)))
        want = 3 if x==3 or y==3 or x and y and x!=y else x or y
        require(z==want,'V41_RANGE_SUM_POSITION')
        checked += 1
    return dict(checked=checked, opposite=opposite, unclassified=len(a)-checked)


def samples(recipe, records, snapshots, rank):
    recipe_check(recipe)
    require(records and not snapshots and count(rank) and rank in (0,1),'V41_RANGE_SAMPLES')
    out = {}
    for key, sample in records.items():
        f = sample['read']
        spans, n = f['spans'], f['valid_rows']
        require(count(n) and 0<n<=2048 and count(sample['step']) and sample['step']>0
                and 1<=len(spans)<=8 and spans[0][0]==0 and spans[-1][1]==n
                and all(count(a) and count(b) and a<b and (i==0 or a==spans[i-1][1])
                        for i,(a,b) in enumerate(spans))
                and key==str(len(spans))+('-single' if len(spans)==n else '-multi'),
                'V41_RANGE_SAMPLE_ROWS')
        require(f['columns']==WIDTH and f['k']==K and f['exponent']==59
                and f['product_exponent']==118 and f['pattern']=='half'
                and f['operands_verified'] is True and f['exact_dot']==0
                and f['reference_prefix_exceeds_fp32'] is True and f['dispatch']==OP
                and n*K*2<=f['input_backing']<=512<<20 and f['weight_backing']==K*WIDTH*2,
                'V41_RANGE_SAMPLE_OPERATOR')
        no_overclaim(f)
        require(f['reduction']==REDUCTION and f['hc']==HC and f['group_name']
                and f['copy_verified'] is True and f['bits_verified'] is True
                and type(f['in_place']) is bool and digest(f['local_sha256'])
                and digest(f['received_sha256']) and f['received_sha256']==f['reduced_sha256'],
                'V41_RANGE_READER')
        for stage in ('local','received'):
            stats = f[stage]
            require(stats['dtype']==common.BF16 and stats['shape']==[n,WIDTH],
                    'V41_RANGE_SAMPLE_TYPE')
            distribution(stats,n*WIDTH)
            expand(f[stage+'_columns'],stats)
        out[key] = dict(f,step=sample['step'])
    return out


def observed(r,rank,micro):
    d = r['cancellation']
    require(micro is True and rank in (0,1) and d['member']==rank and d['members']==[0,1]
            and d['owner']==owner(rank) and d['local_k']==K and d['group_name'],'V41_RANGE_MEMBER')
    no_overclaim(d)
    require(r['role']==ROLE and r['reader']==READER and r['mode']==MODE and r['gain']==1
            and not r['first_failure'] and not r['rejected'] and not r['missing']
            and not r['padding'] and r['persistent_writes']==0 and not r['persistent_sha256']
            and digest(r['membership_sha256']),'V41_RANGE_REPORT')
    c = r['attempts']
    require(all(count(c[k]) for k in ('attempts','consumed','hits','skips','failed'))
            and d['joined']==r['steps']==c['consumed']==c['attempts']==c['hits']==d['operand_reads']
            and count(r['readers']) and count(d['received_rows'])
            and c['hits']<=r['readers']<=d['received_rows'] and count(d['in_place'])
            and d['in_place']<=c['hits'] and not c['failed'] and not c['skips'] and not r['skipped'],
            'V41_RANGE_CALLS')
    batches = r['batches']
    require(all(re.fullmatch('[1-8]-(single|multi)',key) and count(v) for key,v in batches.items())
            and sum(batches.values())==c['hits']
            and sum(int(k.split('-')[0])*v for k,v in batches.items())==r['readers'],
            'V41_RANGE_BATCH')
    if c['hits']:
        for stage in ('local','received'):
            distribution({k:d[stage+'_'+k] for k in KINDS},d['received_rows']*WIDTH)
    return d


def recovery(r,rank,micro):
    observed(r,rank,micro)
    require(not r.get('physical_recovery'),'V41_RANGE_UNEXPECTED_STORAGE')


def wave(reports, previous, *, micro):
    require(set(reports)==set(previous)=={0,1},'V41_RANGE_REPORT_GROUP')
    proof = {}
    shared = None
    for rank,r in reports.items():
        d = observed(r,rank,micro)
        old = previous[rank]
        before = observed(old,rank,micro) if old else {}
        fields = ('attempts','consumed','hits','skips','failed')
        delta = {k:r['attempts'][k]-old.get('attempts',{}).get(k,0) for k in fields}
        rows = d['received_rows']-before.get('received_rows',0)
        readers = r['readers']-old.get('readers',0)
        require(all(count(v) for v in delta.values()) and rows>=readers>=delta['hits']>0
                and all(r['batches'].get(k,0)>=v for k,v in old.get('batches',{}).items())
                and (not before or before['group_name']==d['group_name']),'V41_RANGE_DELTA')
        stages = {}
        for stage in ('local','received'):
            stages[stage] = {k:d[stage+'_'+k]-before.get(stage+'_'+k,0) for k in KINDS}
            distribution(stages[stage],rows*WIDTH)
        identity = rows,readers,delta,r['membership_sha256'],r['batches'],d['group_name'],stages['received']
        require(shared is None or shared==identity,'V41_RANGE_TP_ALIGNMENT')
        shared = identity
        proof[rank] = dict(**delta,valid_rows=rows,readers=readers,operand_reads=delta['hits'],
                           received_elements=rows*WIDTH,**stages)
    return dict(verified=True,by_rank=proof,accumulator_proven=False,output_replaced=False)


def comparison(by_rank):
    require(set(by_rank)=={'0','1'},'V41_RANGE_MISSING_RANK')
    a,b = (by_rank[str(i)] for i in (0,1))
    require(a and a.keys()==b.keys(),'V41_RANGE_SAMPLE_KEYS')
    evidence = {}
    for key in a:
        left, right = a[key],b[key]
        require(all(left[k]==right[k] for k in ('step','spans','group_name','k','valid_rows',
                'dispatch','columns','hc','reduction','received','received_sha256','received_columns')),
                'V41_RANGE_SAMPLE_ALIGNMENT')
        masks = [expand(x['local_columns'],x['local']) for x in (left,right)]
        recv = expand(left['received_columns'],left['received'])
        evidence[key] = dict(steps=left['step'],spans=left['spans'],
                             same_local_mask=masks[0]==masks[1],
                             local=[x['local_columns']['sha256'] for x in (left,right)],
                             received=left['received_columns']['sha256'],
                             **sum_classes(*masks,recv))
    return evidence


def cross_samples(by_rank,reports):
    require(set(reports)=={0,1},'V41_RANGE_SAMPLE_GROUP')
    comparison(by_rank)
    for i,r in reports.items():
        d = observed(r,i,True)
        records = by_rank[str(i)]
        require(len(records)==len({x['step'] for x in records.values()})
                and all(x['step']<=r['steps'] and r['batches'][key]>0
                        and x['group_name']==d['group_name'] for key,x in records.items()),
                'V41_RANGE_SAMPLE_SEQUENCE')
        for stage in ('local','received'):
            for kind in KINDS:
                require(sum(s[stage][kind] for s in records.values())<=d[stage+'_'+kind],
                        'V41_RANGE_SAMPLE_TOTAL')


def report(joined):
    require(set(joined['variants'])=={PUBLIC},'V41_RANGE_VARIANTS')
    case = joined['variants'][PUBLIC]
    recipe_check(case['recipe'])
    require(set(case['routes'])=={'dcat','cfe'} and joined['formal']!=joined['measured']
            and joined['formal_archive']!=joined['measurement_archive']
            and all(digest(joined[k]) for k in ('artifact','formal_archive','measurement_archive')),
            'V41_RANGE_ORIGINALS')
    routes = {}
    for entry,row in [*case['routes'].items(),('measurement',case['measurement'])]:
        require(row['audit'] is True and row['recovery']=='state_verified'
                and digest(row['proof']) and digest(row['query']),'V41_RANGE_CLEAN')
        result = row['cancellation']
        no_overclaim(result)
        ranks = result['by_rank']
        require(result['verified'] is True and set(ranks)=={'0','1'},'V41_RANGE_RECEIPTS')
        for rank, p in ranks.items():
            c = row['counts'][rank]
            require(all(count(c[k]) and p[k]==c[k] for k in
                        ('attempts','consumed','hits','skips','failed'))
                    and p['attempts']==p['consumed']==p['hits'] and not p['skips'] and not p['failed']
                    and p['valid_rows']>=p['readers']>=p['hits']==p['operand_reads']>0
                    and p['received_elements']==p['valid_rows']*WIDTH,
                    'V41_RANGE_COUNTERS')
            for field in ('local','received'):
                distribution(p[field],p['received_elements'])
        require(all(ranks['0'][k]==ranks['1'][k] for k in
                    ('valid_rows','operand_reads','received','consumed')),'V41_RANGE_RANK_TOTALS')
        routes[entry] = dict(ranks=ranks,query_sha256=row['query'],proof_sha256=row['proof'],
            nonfinite_after_sum=ranks['0']['received']['nonfinite'],verified_rows=ranks['0']['valid_rows'])
    return dict(artifact=joined['artifact'], formal_archive=joined['formal_archive'],
                measurement_archive=joined['measurement_archive'], entries=routes,
                sample_columns=comparison(case['samples']),sample_scope='one_per_observed_batch_kind',
                k=K,exact_dot=0,finite_operands=True,exponent=59,pattern='half',
                operator=OP,consumer=[REDUCTION,'aten.copy_.default',HC],output_replaced=False,
                accumulator_proven=False,historical_reproduction=False,qualification_granted=False)
