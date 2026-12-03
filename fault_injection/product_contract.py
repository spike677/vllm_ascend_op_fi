"""Product request policy. No prompt registry, device selectors or admission grant."""
from dataclasses import dataclass


COUNTERS = ('observed', 'eligible', 'attempted', 'applied', 'changed', 'consumed', 'restored', 'failed')
# Native entries remain BLUE A2/TP2-only through product_config/product_binding.
PRODUCT_CANDIDATES = ('15.alias_detach','18.api_half','18.variance_over4','18.variance_under4', '39.output_proxy', '22.wrong_row', '28.fia.denominator_replay', '17.spatial_padding', 'quant.batch_shared_scale', '39.matmul_range', '33.paged_decode', '41.tail_column', '26.fia_destination', '20.buffer_substitute') + ('31.scale_transfer_break', '31.dequant_requant_path', '34.shape_splitk_cast') + ('20.operator_input_precision_transform', '20.operator_input_precision_transform.bits4', '20.operator_input_precision_transform.bits2', '20.operator_input_precision_transform.to_fp16')


@dataclass(frozen=True)
class RequestScope:
    mode: str = 'all'
    def __post_init__(self):
        if self.mode != 'all':
            raise ValueError('PRODUCT_ONLY_ALL_REQUESTS_SUPPORTED')


def request_range(facts, *, max_context=1024, visual=False, max_generation_tokens=4, formal=False):
    """Facts must come from the live scheduler, not the end-user payload."""
    if formal:
        # Request service bounds are facts, not a new qualification claim.
        # Unsafe/unsupported execution forms are skipped without refusing HTTP.
        problems=[];warnings=[]
        if type(max_context) is not int or max_context<1:
            return dict(eligible=False,reasons=['SERVICE_RANGE_UNPROVEN'],warnings=[])
        for key in ('speculative','lora','prompt_embeds'):
            if facts.get(key) is not False:problems.append('UNSUPPORTED_'+key.upper())
        length,generated=facts.get('prompt_length'),facts.get('max_tokens')
        if type(length) is not int or length<2:problems.append('PROMPT_LENGTH_UNPROVEN')
        if type(generated) is not int or generated<1:problems.append('GENERATION_LENGTH_UNPROVEN')
        if type(length) is int and type(generated) is int and length+generated>max_context:
            problems.append('REQUEST_EXCEEDS_ACTUAL_SERVICE_CONTEXT')
        if facts.get('request_count')!=1:warnings.append('CONCURRENT_ATTRIBUTION_UNVALIDATED')
        if facts.get('single_chunk') is not True:warnings.append('CHUNKED_PREFILL_UNVALIDATED')
        if facts.get('fresh_cache') is not True:warnings.append('CACHED_PREFIX_UNVALIDATED')
        if visual and (facts.get('image_count',0)<1 or facts.get('video_count')!=0):
            problems.append('REAL_IMAGE_REQUIRED')
        if visual and facts.get('image_size')!=[64,64]:warnings.append('IMAGE_GRID_OUTSIDE_VALIDATED_RANGE')
        if (type(length) is int and type(generated) is int and (length+generated>1024 or generated>4)):
            warnings.append('OUTSIDE_VALIDATED_RANGE')
        return dict(eligible=not problems,reasons=problems,warnings=warnings)
    problems = []
    if type(max_generation_tokens) is not int or max_generation_tokens not in (4, 16):
        return dict(eligible=False, reasons=['GENERATION_RANGE_UNREVIEWED'])
    for key, expected in (('request_count', 1), ('single_chunk', True), ('fresh_cache', True),
                          ('speculative', False), ('lora', False), ('prompt_embeds', False)):
        if key not in facts or type(facts[key]) is not type(expected) or facts[key] != expected:
            problems.append('UNSUPPORTED_' + key.upper())
    length, generated = facts.get('prompt_length'), facts.get('max_tokens')
    if type(length) is not int or length < 2:
        problems.append('PROMPT_LENGTH_UNPROVEN')
    if type(generated) is not int or not 1 <= generated <= max_generation_tokens:
        problems.append('GENERATION_OUTSIDE_VALIDATED_1_TO_' + str(max_generation_tokens))
    if type(length) is int and type(generated) is int and length + generated > max_context:
        problems.append('CONTEXT_EXCEEDS_VALIDATED_LIMIT')
    if visual:
        if facts.get('image_count') != 1 or facts.get('image_size') != [64, 64] or facts.get('video_count') != 0:
            problems.append('IMAGE_RANGE_NOT_VALIDATED')
    elif facts.get('image_count') != 0 or facts.get('video_count') != 0:
        problems.append('TEXT_ONLY_RANGE')
    return dict(eligible=not problems, reasons=problems)


def summarize_request(request_id, rank, events, *, skipped=(), completed=False):
    counts = dict.fromkeys(COUNTERS, 0)
    sites = []
    for event in events:
        counts['observed'] += 1
        eligible = event.get('eligible', True)
        counts['eligible'] += int(eligible)
        counts['attempted'] += int(eligible)
        for key in ('applied', 'consumed', 'restored', 'failed'):
            counts[key] += int(bool(event.get(key)))
        counts['changed'] += int(event.get('changed', 0) > 0)
        if eligible and not (event.get('applied') and event.get('consumed') and event.get('restored')
                             and event.get('before_sha256') is not None
                             and event.get('before_sha256') == event.get('restored_sha256')):
            counts['failed'] += int(not event.get('failed'))
        site={key: event.get(key) for key in (
            'site', 'eligible', 'reason', 'changed', 'changed_elements', 'nonfinite_before', 'nonfinite_after',
            'consumer_operator', 'consumed', 'restored', 'before_sha256', 'restored_sha256')}
        for key in ('full_range_control_passed','range_reference','non_target_exact','partition_reference',
                    'shape','stride','dtype','after_sha256','rewritten_region','paired_operator_output'):
            if key in event:site[key]=event[key]
        sites.append(site)
    return dict(request_id=request_id, rank=rank, status='NOT_INJECTED' if skipped else 'OBSERVED',
                reasons=list(skipped), coverage=counts, sites=sites,
                changed_elements=sum(e.get('changed_elements', e.get('changed', 0)) for e in events),
                completed=completed, bytes_restored=completed and counts['failed'] == 0,
                model_baseline_comparison='NOT_PERFORMED_FOR_USER_REQUEST')
