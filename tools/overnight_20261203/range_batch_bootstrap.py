"""Night-only trusted Batch setup; published product files are unchanged."""
NAME = 'quant.batch_shared_scale'
SECOND_CANARY = 'What is seven plus six?'


def prompts(first):
    if not isinstance(first, str) or not first or first == SECOND_CANARY:
        raise ValueError('NIGHT_BATCH_DISTINCT_CANARIES_REQUIRED')
    return [first, SECOND_CANARY]


def run_canaries(send, first):
    # Completion of each call precedes the next submission (serial B1).
    return [send(prompt) for prompt in prompts(first)]


def profile(tokens):
    if (type(tokens) is not list or len(tokens) != 2
            or any(type(p) is not list or not 2 <= len(p) <= 1024
                   or any(type(t) is not int or t < 0 for t in p) for p in tokens)
            or len({tuple(p) for p in tokens}) != 2):
        raise ValueError('NIGHT_BATCH_TWO_ACTUAL_CANARIES_REQUIRED')
    return {NAME: dict(mechanism=NAME, mode='PRODUCT_REGISTERED',
                       canary_prompts=[list(p) for p in tokens])}


def configure(worker, options):
    from demoncat.runtime.vllm_ascend.worker_extension.qwen38.bootstrap import authorized, idle
    from demoncat.runtime.vllm_ascend.worker_extension.product_binding import configure_product_profiles
    from demoncat.runtime.vllm_ascend.worker_extension.formal_registration import state as formal_state
    state = authorized(worker, 'product-acceptance', 'configure')
    idle(worker)
    if (worker._suite_configured or set(options) != {'mechanisms', 'censuses', 'canary_tokens', 'native_library', 'native_sha256'}
            or options['mechanisms'] != [NAME] or formal_state(worker) is None
            or worker.model_runner.vllm_config.parallel_config.tensor_parallel_size != 2
            or worker.model_runner.vllm_config.scheduler_config.max_num_seqs != 8):
        raise ValueError('NIGHT_BATCH_DEDICATED_FORMAL_CONFIGURATION_REQUIRED')
    profiles = profile(options['canary_tokens'])
    configure_product_profiles(worker, profiles=profiles, authority=state.authority,
                               operator=state.product_operator)
    # Only trusted harness catalog bookkeeping, exactly as ordinary bootstrap.
    worker._suite_mechanisms = (NAME,)
    worker._suite_persistent = set()
    worker._suite_unavailable = {}
    worker._suite_configured = True
    return dict(rank=worker.rank, status='CONFIGURED_NOT_QUALIFIED',
                mechanisms=[NAME], serial_canaries=2, qualification_granted=False)
