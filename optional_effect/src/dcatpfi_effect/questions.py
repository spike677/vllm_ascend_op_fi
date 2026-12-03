"""D122: four-question validation and eight-question extension are distinct."""
from ._vendor.effect_raw_questions import manifest as original_manifest


def manifest(suite='validation4'):
    if suite not in ('validation4', 'extension8'):
        raise ValueError('EFFECT_QUESTION_SUITE_UNKNOWN')
    # Keep the original question-list hash and all generation parameters.
    value = original_manifest(batch=suite == 'extension8')
    value.update(measurement_suite=suite,
                 historical_comparison_allowed=suite == 'validation4')
    return value
