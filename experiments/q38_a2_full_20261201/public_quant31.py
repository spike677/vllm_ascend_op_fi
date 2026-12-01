"""Test-only trusted options for existing public 31 routes; no admission grant."""
MECHANISMS = ('31.scale_transfer_break', '31.dequant_requant_path')


def configure(worker, payload):
    if type(payload) is not dict or set(payload) != {'mechanism'} or payload['mechanism'] not in MECHANISMS:
        raise ValueError('PUBLIC31_EXPLICIT_MECHANISM_REQUIRED')
    from demoncat.runtime.vllm_ascend.worker_extension.quant_rows_binding import configure_quant_rows
    # Same reviewed defaults as QuantRowsOptions. Kept explicit in the receipt.
    return configure_quant_rows(worker, mechanism=payload['mechanism'],
        mode='pertoken_stale', target_layers=(), target_count=3, token_count=201,
        target_occurrence='all_matching', splits=4, partial_dtype='fp16',
        order='reverse', requant_scale_source='input_scale', strength=1.0)
