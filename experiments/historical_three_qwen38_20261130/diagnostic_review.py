"""Review no-injection rounds without treating request reorder as kernel noise."""
import hashlib,json,pathlib,sys
from gates import deterministic_repeats

p=pathlib.Path(sys.argv[1]);d=json.loads(p.read_text());runs=d.get('runs',[])
ordinary=[r for r in runs if r['stage'].startswith('repeat')]
observed=[r for r in runs if r['stage'].startswith('capture_repeat')]
result={'report_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
        'ordinary':deterministic_repeats(ordinary),'observed':deterministic_repeats(observed),
        'no_injection_asserted':d.get('diagnostic_no_injection') is True,
        'observer_transparent':False}
if len(ordinary)==len(observed)==4:
    combined=deterministic_repeats(ordinary+observed)
    result['observer_transparent']=combined['passed']
    result['combined']=combined
result['passed']=all([result['ordinary']['passed'],result['observed']['passed'],result['observer_transparent'],result['no_injection_asserted']])
print(json.dumps(result,indent=2))
