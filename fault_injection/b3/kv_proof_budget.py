"""Bounded evidence capacity for one validated KV request cohort."""
def proof_limit_for_targets(count):
    # Daily API accepts at most eight requests, eight generated tokens.
    # Keep a bounded full cohort; reaching the cap still invalidates proof.
    if type(count) is not int or count<=0:raise ValueError('B3_KV_TARGET_COUNT_INVALID')
    return min(8192,max(256,count*8*8))


