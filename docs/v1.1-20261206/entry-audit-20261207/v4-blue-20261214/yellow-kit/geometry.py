"""Half-open logical shard intervals. One node, DP=PP=1, no EPLB."""
def predict(model,tp,ep):
    if model not in ('v4','v41') or tp not in (2,8) or ep not in (1,tp):
        raise ValueError('OUTSIDE_PROJECTION')
    vocab=129280
    experts={'v4':256,'v41':384}[model]
    assert vocab%128==0 and vocab%tp==experts%ep==0
    return [dict(rank=i,vocab=[i*vocab//tp,(i+1)*vocab//tp],kv_heads=1,
                 experts=[(i%ep)*experts//ep,(i%ep+1)*experts//ep],
                 tp=list(range(tp)),ep=list(range(tp)) if ep==tp else [i])
            for i in range(tp)]
