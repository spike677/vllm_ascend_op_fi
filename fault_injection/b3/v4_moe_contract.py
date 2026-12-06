"""Read-only post-prepare contracts, not a V4 provider or qualification."""

ROUTES = {
    'MC2': dict(prepare='PrepareAndFinalizeWithMC2.prepare',
                dispatch='TokenDispatcherWithMC2.token_dispatch',
                combine='TokenDispatcherWithMC2.token_combine', mask='mc2_mask'),
    'FUSED_MC2': dict(prepare='PrepareAndFinalizeWithMC2.prepare',
                      dispatch='FusedMC2CommImpl.fused_experts',
                      combine=None, mask='mc2_mask'),
    'ALLTOALL': dict(prepare='PrepareAndFinalizeWithAll2All.prepare',
                     dispatch='TokenDispatcherWithAll2AllV.token_dispatch',
                     combine='TokenDispatcherWithAll2AllV.token_combine', mask='derived_row_join'),
}


def prepared_rows(record):
    """Check observed metadata; never infer padding from zero-valued tensors."""
    def require(ok, reason):
        if not ok: raise ValueError('V4_MOE_' + reason)
    route = record.get('route')
    require(route in ROUTES, 'ROUTE_UNOBSERVED')
    require(record.get('boundary') == 'POST_PREPARE', 'POST_PREPARE_REQUIRED')
    rank, size = record.get('tp_rank'), record.get('tp_size')
    require(type(size) is int and size > 0 and type(rank) is int and 0 <= rank < size, 'TP_GROUP')
    n, out = record.get('input_rows'), record.get('output_rows')
    require(type(n) is int and n >= 0 and type(out) is int and out >= 0, 'ROW_COUNT')
    sp = record.get('replace_allreduce')
    require(type(sp) is bool, 'SP_BRANCH_REQUIRED')
    join = record.get('request_row_ids')
    require(record.get('request_row_join_proven') is True and isinstance(join, list)
            and len(join) == out and all(x is None or isinstance(x, str) and x for x in join), 'ROW_JOIN')
    mask = record.get('mc2_mask')
    if route in ('MC2', 'FUSED_MC2'):
        padded = record.get('padded_num_tokens')
        require(type(padded) is int and padded >= 0 and padded % size == 0, 'PADDED_COUNT')
        require(isinstance(mask, list) and len(mask) == out and all(type(x) is bool for x in mask), 'MC2_MASK')
        if sp:
            require(out == max(n, padded // size), 'SP_PAD_SHAPE')
            require(all(not x for x in mask[n:]), 'SP_PADDING_ACTIVE')
        else:
            require(padded >= n and out == padded // size, 'PAD_SHAPE')
        valid = mask
    else:
        require(mask is None, 'ALLTOALL_HAS_NO_MC2_MASK')
        if sp:
            require(out == n and record.get('upstream_sp_row_join_proven') is True, 'SP_ROW_JOIN_REQUIRED')
            valid = [x is not None for x in join]
        else:
            # Public v0.30.0 implementation pads only when n < TP, then uses
            # tensor_split (uneven shards are possible for n > TP).
            total = max(n, size)
            q, r = divmod(total, size)
            start = rank * q + min(rank, r)
            require(out == q + int(rank < r), 'ALLTOALL_SPLIT_SHAPE')
            valid = [start + i < n for i in range(out)]
    require(valid == [x is not None for x in join], 'PADDING_REQUEST_CONFLICT')
    return dict(route=route, eligible_rows=[i for i, x in enumerate(valid) if x],
                padding_rows=[i for i, x in enumerate(valid) if not x],
                public8_internal_boundary='UNAVAILABLE' if route == 'FUSED_MC2' else 'WAIT_ROW_JOIN',
                row13_status='WAIT_FLOAT_SCORE_AND_SELECTION_PROOF',
                injection_enabled=False, qualification_granted=False)
