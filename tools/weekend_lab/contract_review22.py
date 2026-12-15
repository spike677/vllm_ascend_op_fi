"""Review two installed artifacts before linking *only* the measured calculation."""
from q4_preflight19 import check, read, sha
from q4_compare19 import pack
from service_accept20 import ROOT
from service_reuse20 import contents
from service_trial21 import CONTRACT_WHEEL, WHEEL
from gates_admission21 import CONTRACT, NEXT

CHANGES = {
    'primitives': '传入权重偏置和激活增益，保留旧调用的契约默认值',
    'quant_squeeze_join': '校验整个持久对象规格，主读、相邻行写入和恢复关系不变',
    'quant_squeeze_v2': '外层只统计尚未由消费者计入的拒绝，V1 与 V2 均重验',
    'service_catalogue': '关系描述按同一强度生成，明确第 20 行原址恢复',
    'service_projection': '校验数值域，增益传给计算与所有派生尺度',
    'service_worker': '绑定持久规格，启动载入读者检查，Qwen4 另查实际分派',
    'service_qsa_input': '新增投影主读与索引读者的绑定、别名、流和原址恢复检查',
}
OLD_RESTORE='撤销包装，释放私有操作数'
NEW_RESTORE='矩阵乘后原址恢复相邻编码并核实读者，撤销包装'
PREVIOUS='projection.input_buffer_swap'


def same_behavior(name, before, after):
    expected=dict(before)
    if name==PREVIOUS:
        check(expected['mode']=='previous' and expected['restore']==OLD_RESTORE, 'HISTORY_RESTORE')
        expected['restore']=NEW_RESTORE
    check(expected==after,'CONTRACT_CHANGE:'+name)


def difference():
    old,a=contents(NEXT,WHEEL)
    new,b=contents(CONTRACT,CONTRACT_WHEEL)
    expected={'fault_injection/b3/'+k+'.py':v for k,v in CHANGES.items()}
    actual={p for p in set(a)|set(b) if a.get(p)!=b.get(p)}
    check(actual==set(expected),'UNREVIEWED_ARTIFACT_CHANGE')
    left=read(ROOT/'catalogue-dev5.json')
    right=read(ROOT/'catalogue-dev7.json')
    check(left['build']==old['sha256'] and right['build']==new['sha256']
          and left['public'].keys()==right['public'].keys(),'CATALOGUE_SCOPE')
    cpu=read(ROOT/'cpu-dev7.json')
    checks={'test_qsa_input21.Cases.test_inspect_and_bind_actual_constructor',
            'test_qsa_input21.Cases.test_no_replay_index','test_qsa_input21.Cases.test_no_replay_main',
            'test_service20.Controls.test_failure_accounting_by_event',
            *('test_projection_contract22.ContractSource.test_'+k for k in
              ('runtime_and_description','temporary_gain','persistent_gain_and_undo','unusable_strength'))}
    check(cpu['artifact']==CONTRACT_WHEEL and checks<=set(cpu['passed']) and cpu['isolated']
          and cpu['loaded'].items()<=b.items() and 'fault_injection/b3/service_qsa_input.py' in cpu['loaded'],
          'CPU_CONTRACT')
    review=[]
    for name,entry in right['public'].items():
        prior=left['public'][name]
        if 'semantic' not in entry:
            check(entry==prior,'LEGACY_CHANGE')
            continue
        check(entry['implementation']==CONTRACT_WHEEL and prior['implementation']==WHEEL
              and not entry['qualification_granted'] and entry['profiles']==prior['profiles']
              and entry['source']==prior['source'],'SELECTION_CHANGED')
        same_behavior(name,prior['semantic'],entry['semantic'])
        s=entry['semantic']
        review.append(dict(public=name,row=s['row'],version=s['semantic_version'],gain=s['gain'],
                           invariant=s['invariant'],relation=s['relation'],consumer=s['consumer'],
                           recovery=s['restore'],runtime_retest=True,verify_reader=name==PREVIOUS))
    check(len(review)==9,'COVERAGE')
    return dict(before=WHEEL,after=CONTRACT_WHEEL,reviewed=review,unchanged=len(a.keys() & b.keys()-actual),
        changes={p:dict(before=a.get(p),after=b[p],scope=reason) for p,reason in expected.items()},
        cpu_sha256=sha((ROOT/'cpu-dev7.json').read_bytes()),calculation_only=True,
        qualification_granted=False,field_verified=False)


def checked_contracts(model,rev,variants,current):
    check(read(ROOT/'dev7-difference.json')==difference(),'UNREVIEWED_CONTRACT_DIFF')
    check(variants.keys()==current.keys(),'VARIANT_SET')
    for name,item in variants.items():
        same_behavior(name,item['contract'],current[name]['semantic'])
    if model=='q4':
        from reader_review22 import audit
        result=read(ROOT/(rev+'-readers.json'))
        check(result==audit(rev) and all(w['reader_in_boot_inventory'] for w in result['workers']),
              'READER_PROOF')


if __name__=='__main__':
    doc=difference()
    (ROOT/'dev7-difference.json').write_bytes(pack(doc))
    print(len(doc['changes']), doc['unchanged'], len(doc['reviewed']))
