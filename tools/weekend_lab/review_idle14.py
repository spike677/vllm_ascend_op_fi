"""Compare both lengths independently, keep all samples and original audit receipts."""
import sys,statistics
from ledger_positions import check,read,OUT,BASE,pack,sha

def load(label):
    p=BASE/('dcat-blue-1214-idle-'+label)
    inputs,_=check(p)
    assert read(p,'state')['phase']=='FINISHED'
    return p,sha((p/'SHA256SUMS.json').read_bytes()),inputs

def compare(reference,extended):
    p,a,first=load(reference)
    q,b,last=load(extended)
    assert first['image']==last['image'] and first['files']['latency.py']==last['files']['latency.py']
    summary=dict(reference_sha256=a,extended_sha256=b,image=last['image'],candidate=last['source_manifest'],
                 qualified=False,samples={},audit={},pass_gate=True)
    def review(path,stage):
        s=read(path,stage)
        for n in ('4','8'):
            item=s[n]
            assert len(item['ms'])==7 and statistics.median(item['ms'])==item['median']
            assert item['stable'] and len(set(item['hashes']))==1
            for i in range(9):
                sample=read(path,f'{stage}-{n}-{i}')
                assert sample['request']==read(p,'reference-results-'+n+'-0')['request']
                if i>=2:assert sample['ms']==item['ms'][i-2]
        summary['samples'][stage]=s
        return s
    baseline=review(p,'reference-results')
    for stage in ('idle','active','cleaned'):
        s=review(q,stage)
        for n in ('4','8'):
            delta=(s[n]['median']/baseline[n]['median']-1)*100
            s[n]['overhead_percent']=delta
            s[n]['equal']=s[n]['hashes']==baseline[n]['hashes']
            if stage!='active':
                assert s[n]['equal']
                if delta>=1:summary['pass_gate']=False
            print(stage,n,round(s[n]['median'],2),round(delta,3),s[n]['equal'])
        print(s['card_hbm_mb'])
        if stage=='cleaned' and s['card_hbm_mb']!=baseline['card_hbm_mb']:summary['pass_gate']=False
    for name in ('before-audit','after-audit'):
        audit=read(q,name)
        assert sorted(x['rank'] for x in audit)==[0,1]
        for x in audit:
            assert x['ok'] and not any(x['value'][k] for k in ('owner','active_hooks','installed_dispatchers',
                'installed_kv_dispatchers','kv_leases','method_pins','snapshots','native_regions','hccl_state',
                'hccl_buffer_bytes','pending','recovery_required'))
        summary['audit'][name]=audit
    for op in ('list','enable','status','clean'):assert read(q,op)['exit_code']==0
    ranks=read(q,'status')['ranks']
    assert sorted(r['rank'] for r in ranks)==[0,1]
    result=[]
    for r in ranks:
        sites=r['value']['targets']
        assert sites and all(t['applied']==t['consumed']>0 and not t['failed'] for t in sites)
        result.append(sum(t['consumed'] for t in sites))
    summary['consumed']=result
    print('gate',summary['pass_gate'],result)
    (OUT/('idle-'+extended+'.json')).write_bytes(pack(summary))
if __name__=='__main__':compare(*sys.argv[1:])
