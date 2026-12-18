"""Review rank-local quantization separately from the identity of the transport."""
from hashlib import sha256
import math
from pathlib import Path
import struct

from .dedicated_effects import Archive
from .tp_entry_review import check, replay
from .tp_reference import as_float, as_word, f32, scalar, step_value


def _valid_word(v):
    return type(v) is int and -32768 <= v < 32768 and math.isfinite(as_float(v))


def _codebook(scale):
    # Permit both signs of zero and both clipping endpoints. Reject a shared
    # peak only if at least one send cannot have come from its codebook.
    return {as_word(f32(i * scale)) for i in range(-128, 128)} | {-32768, 0}


def verify_source(e, scale):
    s, send = e['source_sample'], e['send']
    n = math.prod(send['shape'])
    check(type(s['ptr']) is int and s['ptr'] > 0 and s['ptr'] != send['ptr'], 'SOURCE_POINTER')
    check(n >= 64 and s['positions'] == [i*(n-1)//63 for i in range(64)]
          and all(type(v) is int for v in s['positions']), 'SOURCE_COORDINATES')
    check(len(s['words']) == 64 and all(map(_valid_word,s['words'])), 'SOURCE_WORDS')
    check(type(s['peak_index']) is int and 0 <= s['peak_index'] < n
          and _valid_word(s['peak_word']), 'PEAK_COORDINATES')
    peak = abs(as_float(s['peak_word']))
    check(s['peak'] == struct.pack('>f', peak).hex()
          and f32(peak/127) == scale
          and max(abs(as_float(v)) for v in s['words']) <= peak, 'PEAK')
    if s['peak_index'] in s['positions']:
        check(s['words'][s['positions'].index(s['peak_index'])] == s['peak_word'], 'PEAK_WORD')
    result = [scalar(v,scale) for v in s['words']]
    check(result == send['words'], 'SOURCE_ROUNDING')
    return dict(matched=len(result), changed=sum(p != q for p,q in zip(s['words'],result,strict=True)),
                peak=s['peak'], peak_index=s['peak_index'], source=e['source'])


def contrast(pair, measured):
    check(len(pair)==2 and type(measured) is bool, 'CONTRAST_SCOPE')
    scales = [step_value(r['scale_bits']) for r in pair]
    shared = _codebook(max(scales))
    facts = []
    for r, scale in zip(pair,scales,strict=True):
        check(('source_sample' in r) == measured, 'SOURCE_SCOPE')
        values = r['send']['words']
        check(len(values)==64 and all(map(_valid_word,values))
              and set(values) <= _codebook(scale), 'LOCAL_CODEBOOK')
        facts.append(dict(scale=r['scale_bits'], outside_shared=sum(v not in shared for v in values),
                          source_check=verify_source(r,scale) if measured else None))
    return dict(step=pair[0]['step'], same_peak=scales[0]==scales[1], ranks=facts,
                excludes_max_shared=any(x['outside_shared'] for x in facts))


def review(directory, entry):
    """Check the same archive as the entry review; never borrow another window's source."""
    a=Archive(directory)
    try:
        measured=entry.get('measurement_only',False)
        check(entry['members']==[0,1] and entry['both_and_persistent']==2
              and a.metadata==dict(archive=entry['archive'], wheel=entry['wheel'])
              and a.doc('state')['phase']=='FINISHED'
              and a.doc('starting').get('tp_profile',False) is measured, 'LOCATION')
        result=[]
        for cycle in entry['cycles']:
            program=cycle['program']
            label={'dcat':'dcat-entry','dcatpfi-registry':'cfe-entry'}[program]
            status=a.doc(label+'-query-'+str(len(cycle['waves'])-1))
            records=status['ranks']
            check([r['rank'] for r in records]==[0,1] and cycle['states_restored'] is True
                  and cycle['generation']==status['active_key']['key'][2], 'CONTRAST_GENERATION')
            reports=[r['value']['report'] for r in records]
            steps=[]
            for i,pair in enumerate(zip(*(r['receipts'] for r in reports),strict=True),1):
                check(replay(pair,cycle['sum']['dispatch']['model']=='q4',i)
                      ==cycle['sum']['steps'][i-1], 'CONTRAST_STEP')
                steps.append(contrast(pair,measured))
            check(0<len(steps)==cycle['sum']['step_count'], 'CONTRAST_COUNT')
            facts=[r for step in steps for r in step['ranks']]
            checks=[x['source_check'] for x in facts if x['source_check'] is not None]
            result.append(dict(program=program,generation=cycle['generation'],steps=steps,
                               same_peak_steps=sum(x['same_peak'] for x in steps),
                               distinguishable_steps=sum(x['excludes_max_shared'] for x in steps),
                               outside_shared_words=sum(r['outside_shared'] for r in facts),
                               send_words=64*len(facts), independent_words=sum(r['matched'] for r in checks),
                               changed_words=sum(r['changed'] for r in checks) if checks else None))
        return dict(**a.metadata, cycles=result, measured=measured, reviewer=sha256(Path(__file__).read_bytes()).hexdigest(),
                    hypothesis='One common scale max(recorded local FP32 steps) followed by BF16 reconstruction',
                    full_source_available=False,native_proven=False,qualification_granted=False)
    finally:
        a.file.close()
