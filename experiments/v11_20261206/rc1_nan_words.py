"""Read captured IEEE words without normalizing NaNs or granting acceptance."""
import base64,hashlib

LAYOUT={'torch.bfloat16':(2,0x7f80,0x007f),'torch.float16':(2,0x7c00,0x03ff),'torch.float32':(4,0x7f800000,0x007fffff)}


def compare(diagnostic):
    a,b=diagnostic['expected_write'],diagnostic['actual_write']
    sampled=a.get('capture_scope')=='DIFFERENCE_ELEMENTS'
    if sampled != (b.get('capture_scope')=='DIFFERENCE_ELEMENTS'):raise ValueError('CAPTURE_SCOPE_CHANGED')
    positions=a.get('positions')
    if sampled:
        if positions!=b['positions']:raise ValueError('CAPTURE_POSITIONS_CHANGED')
        a,b=a['selected'],b['selected']
    if a['dtype']!=b['dtype'] or a['shape']!=b['shape']:raise ValueError('CAPTURE_LAYOUT_CHANGED')
    size,exp,mant=LAYOUT[a['dtype']]
    def words(record):
        raw=base64.b64decode(record['raw_base64'],validate=True)
        if len(raw)!=record['logical_bytes'] or hashlib.sha256(raw).hexdigest()!=record['logical_sha256']:raise ValueError('CAPTURE_BYTES_CHANGED')
        if len(raw)%size:raise ValueError('CAPTURE_WORD_SIZE')
        return [int.from_bytes(raw[i:i+size],'little') for i in range(0,len(raw),size)]
    def kind(word):
        if word&exp==exp:return 'NaN' if word&mant else 'Inf'
        return 'finite'
    changes=[]
    for i,(x,y) in enumerate(zip(words(a),words(b))):
        if x!=y:changes.append(dict(index=positions[i] if sampled else i,expected=hex(x),actual=hex(y),expected_kind=kind(x),actual_kind=kind(y)))
    only_nan=bool(changes) and all(x['expected_kind']==x['actual_kind']=='NaN' for x in changes)
    return dict(stage=diagnostic['stage'],scope='sampled_difference_elements' if sampled else 'full_captured_tensor',
                differing_captured_words=len(changes),first_words=changes[:16],all_captured_differences_are_nan_payloads=only_nan,
                canonicalization_root_cause='UNPROVEN_REPLAY_REQUIRED',strict_bytes_equal=not changes,
                qualification_granted=False,normalization_used=False)
