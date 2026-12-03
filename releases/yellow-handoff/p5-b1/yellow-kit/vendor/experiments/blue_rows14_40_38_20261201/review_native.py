"""Native B adds actual intercepted-buffer/reference and runtime-switch proof."""
import hashlib,json,sys
from pathlib import Path
from review_row38 import review
HERE=Path(__file__).resolve().parent

def review_native(root,negative):
    result=review(root,negative);issues=result['issues']
    build=json.loads((root/'evidence/native-build.json').read_bytes())
    library=root/'evidence'/build['library']['file']
    if hashlib.sha256(library.read_bytes()).hexdigest()!=build['library']['sha256']:issues.append('NATIVE_BUILD_SHA_MISMATCH')
    if build.get('cann_root')!='/usr/local/Ascend/cann-9.1.0':issues.append('NATIVE_CANN_IDENTITY')
    negative_build=json.loads((negative/'evidence/native-build.json').read_bytes())
    if any(negative_build.get(k)!=build.get(k) for k in ['source','library','dependencies','cann_root']):issues.append('NATIVE_NEGATIVE_BUILD_DIFFERENT')
    for rank in [0,1]:
        records=[json.loads(s) for s in (root/f'evidence/row38-rank{rank}.jsonl').read_text().splitlines()]
        for record in records:
            events=record['events']
            if not all(e.get('native_reference_exact') and e.get('native_off_after_call') and e.get('native_library_sha256')==build['library']['sha256'] for e in events):issues.append('NATIVE_REFERENCE_OR_SWITCH')
        pid=records[0]['pid'];audit=[json.loads(s) for s in (root/f'evidence/hccl-{pid}.jsonl').read_text().splitlines()]
        quant=[x for x in audit if x.get('phase')=='quantized_before_real_hccl'];completed=[x for x in audit if x.get('phase')=='real_completed']
        events=[e for record in records for e in record['events']]
        if len(quant)!=len(events) or len(completed)!=len(events) or not all(x.get('result')==0 for x in completed):issues.append('NATIVE_REAL_CALL_COVERAGE')
        if len(quant)==len(events) and any(int(x['send'],16)!=e['argument_data_ptr'] for x,e in zip(quant,events)):issues.append('NATIVE_OPERAND_POINTER_JOIN')
    n=json.loads((negative/'evidence/report.json').read_bytes())
    if not n.get('native_quantized_before_hccl'):issues.append('NATIVE_MISSING_RANK_ENTRY')
    result.update(status='PASSED' if not issues else 'NOT_PASSED',issues=sorted(set(issues)),native_build=build)
    return result

if __name__=='__main__':
    result=review_native(HERE/'evidence'/sys.argv[1],HERE/'evidence'/sys.argv[2]);(HERE/(sys.argv[1]+'-review.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
