"""D122: four-question validation and eight-question extension are distinct."""
from ._vendor.effect_raw_questions import manifest as original_manifest
from ._vendor.effect_raw import canonical
import hashlib


def manifest(suite='validation4', mechanism=None):
    if suite not in ('validation4', 'extension8'):
        raise ValueError('EFFECT_QUESTION_SUITE_UNKNOWN')
    # Keep the original question-list hash and all generation parameters.
    value = original_manifest(batch=suite == 'extension8')
    if mechanism=='external.row14_int8_token_post':
        # Exact existing KV workload; a short prompt would drop its trigger.
        prefix='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. '
        for question in value['questions']:question['prompt']=prefix+question['prompt']
        value['sha256']=hashlib.sha256(canonical(value['questions'])).hexdigest()
    value.update(measurement_suite=suite,
                 historical_comparison_allowed=suite == 'validation4')
    return value
