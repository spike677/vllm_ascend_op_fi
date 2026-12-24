"""Offline evidence for Unicode Han candidates and actual API token pairs.

Input is public answer text only. No hidden reasoning, prompts or Worker sampling
hooks are needed. A vocabulary is data and can never change runtime behavior.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
from dcatpfi_tools.effect_distribution import Distribution, LEXICON, NAMES, require
from dcatpfi_tools.effect_han_data import COMPLEX_HAN, THIRD


def checked(entries,expected):
    items=[]
    for row in entries:
        require(type(row) is list and len(row)==2,'POOL_ROW')
        ids,ch=row
        require(type(ids) is list and len(ids) in (1,2)
                and all(type(k) is int and k>=0 for k in ids)
                and isinstance(ch,str) and ch in COMPLEX_HAN,'POOL_ENTRY')
        items.append((tuple(ids),ch))
    rows=dict(items)
    chars=set(rows.values())
    require(0<len(rows)==len(items)==len(chars) and all(
        len(k)==1 or k[:1] not in rows for k in rows),'POOL_AMBIGUOUS')
    require(hashlib.sha256(repr(sorted(items)).encode()).hexdigest()==expected,'POOL_IDENTITY')
    return rows


def load_pool(path):
    f=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    p=f['pools'][NAMES[2]]
    require(p['summary']['strategy']==LEXICON,'POOL_VERSION')
    return checked(p['entries'],p['summary']['pool_sha256'])


def decode_evidence(table,text,ids=None):
    """Match complete output characters. A bare prefix is never a pair."""
    singles={k[0]:ch for k,ch in table.items() if len(k)==1}
    pairs={k:ch for k,ch in table.items() if len(k)==2}
    heads={a for a,b in pairs}
    chars=set(table.values())
    visible=Counter(ch for ch in text if ch in chars)
    values=dict(pool_chars=sum(visible.values()),distinct_pool_chars=len(visible),
                single_pool_chars=sum(visible[x] for x in singles.values()),
                double_pool_chars=sum(visible[x] for x in pairs.values()),
                replacement=text.count('\ufffd'),tier3=sum(ch in THIRD for ch in text),
                api_token_evidence=ids is not None)
    if ids is None:
        return values
    require(isinstance(ids,list) and all(type(i) is int and i>=0 for i in ids),'TOKEN_AXIS')
    single=Counter()
    double=Counter()
    unmatched=end=0
    pos=0
    while pos<len(ids):
        token=ids[pos]
        if token in singles:
            single[singles[token]]+=1
        elif token in heads:
            if pos+1==len(ids):
                end+=1
            elif (token,ids[pos+1]) in pairs:
                double[pairs[token,ids[pos+1]]]+=1
                pos+=1
            else:
                # Other continuations may form ordinary, perfectly valid Han.
                unmatched+=1
        pos+=1
    return dict(**values,single_ids=sum(single.values()),double_ids=sum(double.values()),
                single_and_text=sum((single&visible).values()),double_and_text=sum((double&visible).values()),
                noncandidate_continuations=unmatched,terminal_prefix=end,
                token_text_disagree=visible!=(single+double))


def byte_evidence(table,pieces,text,ids):
    """Review delivered IDs only. A pending byte can be a natural prefix.

    Report every fragment, including ones outside the candidate lexicon.
    The API may omit an unfinished trailing codepoint. No causal claim is
    made from membership in a character pool.
    """
    import codecs
    require(type(text) is str and type(ids) is list and
            all(type(i) is int and i>=0 and type(pieces.get(i)) is bytes and pieces[i]
                for i in ids),'DELIVERED_BYTES')
    decoder=codecs.getincrementaldecoder('utf-8')('replace')
    pending=unsafe=broken=starts=0
    emitted=[]
    for i,token in enumerate(ids):
        before=bool(decoder.getstate()[0])
        pending+=before
        if (token,) in table or tuple(ids[i:i+2]) in table:
            starts+=1
            unsafe+=before
        chunk=decoder.decode(pieces[token],final=False)
        broken+=int(before and '\ufffd' in chunk)
        emitted.append(chunk)
    return dict(decode_equal=''.join(emitted)==text, pending_at_end=bool(decoder.getstate()[0]),
                positions=len(ids), pending_before=pending, interrupted=broken,
                api_replacement=text.count('\ufffd'),decoded_replacement=sum(s.count('\ufffd') for s in emitted),
                candidate_starts=starts,open_before_start=unsafe)


def export_local(path,width,eos,trust=False):
    from vllm.tokenizers.registry import get_tokenizer
    require(path.is_dir(),'LOCAL_MODEL_DIRECTORY')
    t=get_tokenizer(str(path.resolve()),trust_remote_code=trust)
    algo=Distribution('MRv2',NAMES[2],'high',t,width,eos)
    entries=sorted([list(k) if isinstance(k,tuple) else [k],ch] for k,ch in algo.rare.items())
    checked(entries,algo.pool['pool_sha256'])
    return dict(pools={NAMES[2]:dict(summary=algo.pool,entries=entries)})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',required=True,type=Path)
    p.add_argument('--vocab',required=True,type=int)
    p.add_argument('--eos',type=int,nargs='*',default=[])
    p.add_argument('--expected-sha256',required=True)
    p.add_argument('--trust-reviewed-code',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=export_local(a.model_dir,a.vocab,a.eos,a.trust_reviewed_code)
    pool=data['pools'][NAMES[2]]
    require(pool['summary']['pool_sha256']==a.expected_sha256,'POOL_WORKER_MISMATCH')
    with a.out.open('x',encoding='utf-8') as f:
        json.dump(data,f,ensure_ascii=False)
