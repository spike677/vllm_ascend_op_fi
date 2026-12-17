"""Validate per-choice wire evidence for skip_tokenizer_init measurements."""
import math


def require(test, label):
    if not test:
        raise ValueError(label)


def selected_scores(record, choices):
    request=record['score_request']
    require(request['token_ids'] is True and type(request['logprobs']) is int
            and request['logprobs']==1 and len(choices)==len(request['returned']),
            'WIRE_SCORE_PROTOCOL')
    counts=[]
    for index,choice in enumerate(choices):
        ids=choice['token_ids']
        require(choice['index']==index and ids==record['tokens'][index]
                and choice['prompt_token_ids']==record['prompts'][index], 'WIRE_CHOICE')
        data=choice.get('logprobs') or {}
        scores=data.get('token_logprobs') or []
        require(len(scores)==request['returned'][index], 'WIRE_COUNT')
        if not scores:
            counts.append(dict(index=index,requested=len(ids),returned=0,finite=0))
            continue
        tokens=data.get('tokens')
        require(len(ids)==len(scores) and tokens==[f'token_id:{n}' for n in ids], 'WIRE_TOKEN_IDS')
        top=data.get('top_logprobs')
        require(isinstance(top,list) and len(top)==len(ids),'WIRE_TOP_LENGTH')
        finite=0
        for token,lp,table in zip(tokens,scores,top,strict=True):
            if type(lp) in (float,int) and math.isfinite(lp) and -9999<lp<=0:
                require(isinstance(table,dict) and token in table and table[token]==lp,
                        'WIRE_SELECTED_SCORE')
                finite+=1
        counts.append(dict(index=index,requested=len(ids),returned=len(scores),finite=finite))
    return counts
