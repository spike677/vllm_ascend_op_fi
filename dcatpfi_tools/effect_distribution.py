"""Bounded score changes for ordinary decoding. No token selection or model paths."""
import hashlib
from time import perf_counter
from dataclasses import dataclass

from .effect_channels import Channels, SCRIPTS, WINDOW, script_of

NAMES = ('effect.repeat', 'effect.garbled', 'effect.rare_char', 'effect.output_degrade')
FINITE = (*NAMES,*SCRIPTS)
NAN = 'effect.nan'
HISTORY = 12
_RATES = {'low':(12,22),'medium':(24,43),'high':(36,64)}
# (local spread multiplier, absolute cap in logit units). Native penalties
# follow this point in MRv2 and precede it in MRv1. Base tiers before effect-specific ceilings.
LEVELS = {
    'MRv1': {'low': (0.8, 2.), 'medium': (2.2, 5.), 'high': (5., 10.)},
    'MRv2': {'low': (0.9, 2.), 'medium': (2.5, 5.5), 'high': (5.5, 11.)},
}
# Rare content tokens have a wider gap than a recent continuation. Give the
# selected subset a larger finite budget. Keep its ceiling independent of the gap.
_GAP = {'low':0.28, 'medium':0.60, 'high':0.90}
# MRv2 applies its native repetition penalty after this hook. Keep one
# absolute ceiling for both the gap adaptation and any penalty allowance.
_REPEAT_HEADROOM = 2.
# A narrow tail need not imply a close race at the top. These are absolute
# per-logit bounds including native penalty headroom, independent of vocab.
_HIGH_CROSSING = 32.
_HIGH_DEGRADE = 22.


def budget_for(kind, name, level):
    gain, cap = LEVELS[kind][level]
    if level=='high':
        if kind=='MRv2' and name==NAMES[0]:
            return gain, _HIGH_CROSSING
        if name in SCRIPTS:
            return 2*gain, _HIGH_CROSSING
        if name==NAMES[3]:
            return gain, _HIGH_DEGRADE
    if name == NAMES[2] or name in SCRIPTS:
        return 2*gain, 2*cap
    if name == NAMES[1] and level == 'high':
        return gain*2, cap
    return gain, cap


# Generated offline from the audited Unicode database. Complexity and
# exclusion of common forms do not establish corpus frequency.
from .effect_han_data import COMPLEX_HAN as RARE
LEXICON = 'unihan-17-strokes18-context-v3'
ANCHORS = ('观星','云层','记录','城市','这是','春天的清晨，')


def require(condition, why):
    if not condition:
        raise ValueError(why)


@dataclass(frozen=True)
class Row:
    request: str
    position: int
    seed: int
    # A bounded suffix of committed output only.
    tail: tuple
    # Declared stop tokens are never changed, even before minimum length.
    reserved: tuple = ()
    termination: tuple | None = None
    temperature: float | None = None
    channel: str = 'unknown'
    can_score: bool = True
    remaining: int | None = None
    follow: int | None = None
    proposed: bool = False
    retry: bool = False
    repetition_penalty: float = 1.


def _continuations(tokenizer, possible):
    # Prefix-sensitive tokenizers can add a leading word-start ID for an
    # isolated character. Validate appends separately, once during prepare.
    def encode(s):
        return list(tokenizer.encode(s,add_special_tokens=False))
    try:
        anchors=[(s,encode(s)) for s in ('观星','云层','记录')]
        if not all(ids and tokenizer.decode(ids,skip_special_tokens=False)==s for s,ids in anchors):
            return {}
    except (KeyError,IndexError,TypeError,ValueError,UnicodeError):
        return {}
    out={}
    for i,ch in possible.items():
        try:
            if all(encode(s+ch)==ids+[i] and
                   tokenizer.decode(ids+[i],skip_special_tokens=False)==s+ch for s,ids in anchors):
                out[i]=ch
        except (KeyError,IndexError,TypeError,ValueError,UnicodeError):
            continue
    return out


def _cut_safe(tokenizer, pair, ch, bases, strict_bytes):
    """A native stop, mask or shard move can cut a pair after its first ID."""
    head, suffix = pair
    decode = lambda ids: tokenizer.decode(ids,skip_special_tokens=False)
    piece = getattr(tokenizer,'decode_single_token_bytes',None)
    if callable(piece):
        strict_bytes = True
    else:
        piece = getattr(getattr(tokenizer,'model',None),'decode_single_token_bytes',None)
    try:
        alone = decode([head])
        if not alone or '\ufffd' in alone or any('\ufffd' in decode(ids+[head]) for _,ids in bases):
            return False
        if callable(piece):
            raw = piece(head)
            # Some context-dependent legacy wrappers expose a different
            # underlying byte vocabulary. Never mix byte spaces for a
            # generation-only wrapper. Auto/body require a safe byte cut.
            if strict_bytes or raw+piece(suffix)==ch.encode('utf-8'):
                return isinstance(raw,bytes) and bool(raw.decode('utf-8',errors='strict'))
        return True
    except (TypeError,ValueError,KeyError,IndexError,UnicodeError,OverflowError):
        return False


def han_tokens(tokenizer, usable, *, strict_bytes=False):
    """Screen whole characters by exact appends. Never take an isolated word-start."""
    encode=lambda s:list(tokenizer.encode(s,add_special_tokens=False))
    decode=lambda ids:tokenizer.decode(ids,skip_special_tokens=False)
    errors=(KeyError,IndexError,TypeError,ValueError,UnicodeError)
    try:
        bases=[(s,encode(s)) for s in ANCHORS]
        if not all(ids and decode(ids)==s for s,ids in bases):
            return {}
    except errors:
        return {}
    table={}
    for ch in sorted(RARE):
        seq=None
        try:
            for s,ids in bases:
                encoded=encode(s+ch)
                add=tuple(encoded[len(ids):])
                if (encoded[:len(ids)]!=ids or len(add) not in (1,2)
                        or any(i not in usable for i in add)
                        or (seq is not None and seq!=add) or decode(encoded)!=s+ch):
                    break
                seq=add
            else:
                if len(seq)==1 or _cut_safe(tokenizer,seq,ch,bases,strict_bytes):
                    table[seq]=ch
        except errors:
            continue
    return {k:v for k,v in table.items() if len(k)==1 or k[:1] not in table}


def vocabulary(tokenizer, width, eos=(), *, check_rare=True, cached=None, report=None, script=None, controls=(), strict_bytes=False):
    t0=perf_counter()
    entries=tokenizer.get_vocab()
    vocab=set(entries.values())
    protected = set(tokenizer.all_special_ids).union(eos,controls)
    # Some tokenizers keep reserved model-control entries outside all_special_ids.
    for idx,token in (getattr(tokenizer,'added_tokens_decoder',None) or {}).items():
        if getattr(token,'special',False):
            protected.add(int(idx))
    protected.update(idx for token,idx in entries.items()
                     if token.startswith('<|') and token.endswith('|>'))
    for key in ('eos_token_id','bos_token_id','pad_token_id','unk_token_id'):
        n = getattr(tokenizer,key,None)
        if n is not None:
            protected.add(n)
    require(type(width) is int and width > 1 and vocab and
            all(type(i) is int and i >= 0 for i in vocab), 'EFFECT_VOCAB')
    usable = frozenset(i for i in vocab if i < width and i not in protected)
    require(len(usable) >= 2, 'EFFECT_NO_CONTENT')
    rare = {}
    if not check_rare:
        return usable, rare
    # Reuse only on this Worker, with the very same tokenizer, vocabulary,
    # declared width, special/EOS set and tier definition.
    key=(width,frozenset(protected),LEXICON,script,strict_bytes)
    if (cached and cached['tokenizer'] is tokenizer and cached['key']==key
            and cached['entries']==entries):
        if report is not None:
            report.update(cached['report'],cache_hit=True,prepare_ms=round((perf_counter()-t0)*1000,3))
        return usable,cached['rare']
    append_only=False
    if script is None:
        table=han_tokens(tokenizer,usable,strict_bytes=strict_bytes)
        rare={k[0] if len(k)==1 else k:v for k,v in table.items()}
        single=sum(len(k)==1 for k in table)
    else:
        possible={}
        for i in sorted(usable):
            try:
                ch=tokenizer.decode([i],skip_special_tokens=False)
                if script_of(ch)==script:
                    possible[i]=ch
                    if list(tokenizer.encode(ch,add_special_tokens=False))==[i]:
                        rare[i]=ch
            except (UnicodeDecodeError,ValueError,KeyError,IndexError):
                continue
        if not rare and possible:
            rare.update(_continuations(tokenizer,possible))
            append_only=bool(rare)
        single=len(rare)
    normalized=sorted(((k,) if isinstance(k,int) else k,ch) for k,ch in rare.items())
    prefixes={k[0] for k,ch in normalized if len(k)==2}
    info=dict(append_only=append_only,strategy=script or LEXICON,
              small_pool=len(rare)<12,available=len(rare),single=single,double=len(rare)-single,
              prefixes=len(prefixes),screened=len(RARE) if script is None else None,
              cache_hit=False,pool_sha256=hashlib.sha256(repr(normalized).encode()).hexdigest(),
              prepare_ms=round((perf_counter()-t0)*1000,3))
    if cached is not None:
        cached.clear()
        cached.update(tokenizer=tokenizer,key=key,entries=dict(entries),report=info,rare=rare)
    if report is not None:
        report.update(info)
    return usable,rare


def _repeat(tail):
    if not tail:
        return ()
    # Prefer the continuation with the longest matching context.
    for n in range(min(WINDOW//2,len(tail)-1),0,-1):
        for i in range(len(tail)-n-1,-1,-1):
            if tail[i:i+n] == tail[-n:]:
                return (tail[i+n],)
    # No match yet. The last token remains a fallback, while restarting
    # at offsets 2..4 can seed a short phrase for the same matcher.
    return tuple(dict.fromkeys(tail[-4:][::-1]))


def _key(row):
    raw = f'{row.request!r}/{row.position}/{row.seed}'.encode()
    return int.from_bytes(hashlib.blake2s(raw,digest_size=8).digest(),'big')


def _noise(ids, row):
    import torch
    h = _key(row)
    # Stateless by logical request, step, seed and global token. Include
    # neither rank nor slot. Stay in exact int64 arithmetic before scaling.
    n = (ids * (1 + h % 1000002) + (h >> 17) % 1000003) % 1000003
    n = ((n * n + 31*n + 1) % 1000003).to(torch.float32)
    return (n / 500001.) - 1.


class Distribution:
    def __init__(self, kind, name, level, tokenizer, width, eos, cached=None, *, scope='generation', reasoning=None):
        self.gain,self.cap = budget_for(kind,name,level)
        script=SCRIPTS.get(name)
        require(scope in ('generation','body','auto'),'EFFECT_SCOPE')
        self.channels=Channels(tokenizer,scope!='generation' and kind=='MRv2',script,
                               auto=scope=='auto',reasoning=reasoning)
        require(scope!='body' or self.channels.framed,'EFFECT_BODY_UNAVAILABLE')
        self.history=WINDOW if name==NAMES[0] else HISTORY
        self.has_pool=name==NAMES[2] or bool(script)
        self.ranked = self.has_pool or kind == 'MRv2' and name==NAMES[0]
        self.width,self.name = width,name
        self.pool={}
        self.usable,self.rare = vocabulary(tokenizer,width,eos,check_rare=self.has_pool,
                                          cached=cached,report=self.pool,script=script,
                                          controls=self.channels.controls,strict_bytes=scope!='generation')
        self.usable=self.usable.difference(self.channels.controls)
        self.protocol_ids=tuple(sorted(i for i in self.channels.protocol
                                       if type(i) is int and 0<=i<width))
        self.pool_ids=tuple(sorted(k for k in self.rare if isinstance(k,int)))
        self.pairs={}
        for k in self.rare:
            if isinstance(k,tuple):
                self.pairs.setdefault(k[0],[]).append(k[1])
        self.prefix_ids=tuple(sorted(self.pairs))
        self.suffix_ids={}
        self.eos=tuple(sorted({i for i in (*eos,getattr(tokenizer,'eos_token_id',None))
                               if type(i) is int and 0<=i<width}))
        self.end_skips=0
        self.level = level
        self.rare_rate,self.degrade_rate = _RATES[level]
        if script:
            self.rare_rate={'low':2,'medium':4,'high':11}[level]
            require(self.rare,'EFFECT_NO_SCRIPT_TOKENS')
        require(name in FINITE, "EFFECT_UNKNOWN")
        self.mask = None
        require(name != NAMES[2] or self.rare, 'EFFECT_NO_RARE_TOKENS')

    def _segment(self,row):
        # A stop, padding/control ID or another channel splits history.
        tail=row.tail[-WINDOW:]
        for i in range(len(tail)-1,-1,-1):
            if tail[i] not in self.usable or tail[i] in row.reserved:
                tail=tail[i+1:]
                break
        return tail

    def _continuation(self,row):
        tail=self._segment(row)
        if not tail or not self.channels.character_boundary(tail):
            return ()
        ids=_repeat(tail)
        piece=self.channels.standalone(ids[0])
        if not piece:
            return ()
        # A matched continuation and isolated punctuation keep their old
        # semantics. Do not start a new loop at a space or byte fragment.
        if len(ids)==1 or not any(ch.isalnum() for ch in piece):
            return ids[:1]
        starts=[]
        for token in ids[1:]:
            word=self.channels.standalone(token)
            if not word:
                break
            if any(ch.isalnum() for ch in word):
                starts.append(token)
        # MRv1 runs after native penalties. Preserve its last-token tie
        # break. The MRv2 target prefers a phrase on otherwise equal scores.
        return (*starts,ids[0]) if self.ranked else (ids[0],*starts)

    def _repeat_id(self, raw, live, row):
        import torch
        choices=self._continuation(row)
        if not choices:
            return None
        ids=torch.tensor(choices,dtype=torch.long,device=raw.device)
        if len(choices)==1:
            return ids
        # Boost one legal start only. No device score or proposed ID is cached.
        scores=raw[ids].masked_fill(~live[ids],-torch.inf)
        return ids.gather(0,scores.argmax(dim=0,keepdim=True))

    def _supplement(self,row):
        # Prefer indivisible characters. Allow a pair after two single
        # occurrences in the cooldown window, at most one pair per window.
        if not self.pairs or row.retry or row.remaining is None or row.remaining<2:
            return False
        if not self.pool_ids:
            return True
        tail=row.tail[-HISTORY:]
        if not any(t not in tail and t not in row.reserved for t in self.pool_ids):
            return True
        return (sum(t in self.rare for t in tail)>=2 and
                not any(pair in self.rare for pair in zip(tail,tail[1:])))

    def _ranked(self, raw, live, row, scale, best, budget, follow, permit):
        import torch
        if self.name == NAMES[0]:
            ids = self._repeat_id(raw,live,row)
            if ids is None:
                return None
            weight = 1.
        else:
            pair_start=False
            if follow is not None:
                pool=self.suffix_ids[follow]
            elif self._supplement(row):
                pool=self.head_ids
                pair_start=True
            else:
                pool=self.rare_ids
            if not pool.numel():
                return None
            allowed = live[pool] & permit
            if row.tail:
                recent = torch.tensor(row.tail[-HISTORY:],device=raw.device)
                allowed &= ~(pool[:,None] == recent).any(1)
            if pair_start:
                # Avoid starting a pair with no legal completion in this row.
                # Recheck the actual next-row mask when that position exists.
                available=live[self.suffix_flat]
                if row.tail:
                    available &= ~(self.suffix_flat[:,None]==recent).any(1)
                ends=available.long().cumsum(0)[self.suffix_last]
                allowed &= ends>torch.cat((ends.new_zeros(1),ends[:-1]))
            noise = _noise(pool,row)
            priority = torch.where(allowed,raw[pool]+scale*noise,-torch.inf)
            # Ascending vocabulary order breaks exact ties across TP copies.
            limit=1 if self.channels.script else 12
            which = priority.argsort(descending=True, stable=True)[:limit]
            ids = pool[which]
            weight = torch.where(allowed[which], .93+.07*noise[which], 0.)
        gap = (best-raw[ids]).clamp_min(0.)
        adaptive = _GAP[self.level]*(gap+torch.sqrt(gap*scale))
        change = torch.maximum(budget,adaptive)*weight
        if self.level=='high' and (self.name==NAMES[0] or self.channels.script):
            # Only a legal continuation or a selected script token may
            # challenge a confident leader. Zero-weight entries stay inert.
            margin = scale.clamp(1., 1.5)
            crossing = gap + margin
            if self.channels.script:
                crossing = torch.where(weight>0, crossing, 0.)
            change = torch.maximum(change, crossing)
        penalty = row.repetition_penalty
        if (self.name==NAMES[0] and self.level=='high' and
                type(penalty) in (int,float) and 1.<penalty<float('inf')):
            # The candidate occurred in the output or this conditional draft
            # prefix. Estimate the loss on its boosted score, not the raw one.
            # Never alter the native penalty, a leader or the shared hard cap.
            p = min(penalty,2.)
            raised = raw[ids]+change.clamp(max=self.cap)
            loss = torch.where(raised>0,raised*(1.-1./p),-raised*(p-1.))
            change = change+torch.where(gap>0,loss.clamp(0.,_REPEAT_HEADROOM),0.)
        return ids, change

    def _degrade(self,raw,ranked,scale,row):
        import torch
        # Only the leading content band competes. Leave the fifth score
        # and all ties at that boundary alone. Do not lower below the band.
        ids = ranked.indices[:4]
        head = ranked.values[:4]
        floor = ranked.values[4] if self.width>4 else raw.new_tensor(-torch.inf)
        noise = _noise(ids,row)
        # Local dispersion, nearest gap and width of the leading band are
        # distinct statistics. Keep the original tiers for close races.
        finite=torch.where(torch.isfinite(head),head,head[0])
        gap=(finite[0]-finite[1]).clamp(min=0)
        span=(finite[0]-finite[-1]).clamp(min=0)
        contrast=0.60+0.45*gap/(gap+scale)+0.25*span/(span+scale)
        budget=(scale*self.gain*contrast).clamp(max=self.cap)
        penalty = budget*(0.84+0.16*noise)
        rival = (head[0]-head).clamp(min=0).minimum(budget*0.22) * noise
        if self.level=='high':
            # On low-entropy steps share the gap between leader suppression
            # and bounded competition from the next three content tokens.
            # Do not move the floor, or spend an unbounded amount on outliers.
            pressure = (gap*0.84).clamp(max=self.cap)
            penalty = torch.where(gap>=4., penalty.maximum(pressure), penalty)
            boost = (finite[0]-finite).clamp_min(0.).minimum(pressure*(0.33+0.03*noise))
            rival = torch.where(gap>=4., boost, rival)
        change = torch.where(head==head[0],-penalty,rival)
        return ids,torch.where(head>floor,change.maximum(floor-head),0.)

    def apply(self, logits, rows, *, detail=None):
        """Copy once. Count changes to the actual dtype, before delegation."""
        import torch
        require(logits.ndim==2 and logits.shape==(len(rows),self.width)
                and logits.dtype in (torch.float32,torch.float16,torch.bfloat16), 'EFFECT_FULL_LOGITS')
        if not any(row is not None and row.can_score for row in rows):
            return logits,0,0
        if self.mask is None or self.mask.device != logits.device:
            self.mask = torch.tensor([i in self.usable for i in range(self.width)],
                                     device=logits.device,dtype=torch.bool)
            if self.ranked and self.has_pool:
                def index(ids):
                    return torch.tensor(sorted(ids),dtype=torch.long,device=logits.device)
                self.rare_ids=index(self.pool_ids)
                self.head_ids=index(self.prefix_ids)
                if self.pairs:
                    from itertools import accumulate
                    lengths=[len(self.pairs[k]) for k in self.prefix_ids]
                    self.suffix_flat=torch.tensor([t for k in self.prefix_ids for t in sorted(self.pairs[k])],
                                                  dtype=torch.long,device=logits.device)
                    self.suffix_last=index([n-1 for n in accumulate(lengths)])
                    self.suffix_ids=dict(zip(self.prefix_ids,self.suffix_flat.split(lengths),strict=True))
        out = logits.clone()
        deltas=[]
        guarded=[]
        marks=[]
        prior=None
        for i,row in enumerate(rows):
            last_start,prior=prior,None
            if row is None or not row.can_score or (self.has_pool and row.remaining==0):
                continue
            follow,permit=row.follow,True
            if self.pairs and row.tail and row.tail[-1] in self.pairs:
                prefix=row.tail[-1]
                if row.proposed and last_start is not None:
                    prev,targets,written=last_start
                    if prev.request==row.request and prev.position+1==row.position:
                        # Conditional only. No proposal is stored as a pending start.
                        follow=prefix
                        permit=((targets==prefix)&written).any()
                if follow!=prefix or prefix in row.reserved:
                    continue
            elif follow is not None:
                continue
            if self.has_pool and follow is None:
                if not row.retry and _key(row)%100 >= self.rare_rate:
                    continue
                # Only a proven, boosted start owns its continuation. A
                # natural fragment (including non-candidate bytes) must finish
                # under native sampling, even if a retry was due here.
                if (row.tail and (self.channels.piece or row.tail[-1] not in self.rare) and
                        not self.channels.character_boundary(row.tail)):
                    continue
            if self.name==NAMES[3] and _key(row)%100 >= self.degrade_rate:
                continue
            if self.channels.script and not self.channels.han_passage(self._segment(row)):
                continue
            raw = logits[i].float()
            live = self.mask & torch.isfinite(raw)
            if row.reserved:
                ids=torch.tensor(row.reserved,dtype=torch.long,device=raw.device)
                live[ids]=False
            ranked = raw.masked_fill(~live,-torch.inf).topk(min(32,self.width))
            top = ranked.values
            count = torch.isfinite(top).sum()
            # A degenerate row, NaN or +inf is left untouched. Negative
            # infinity is a native mask and is never selected for writing.
            ok = (count>=2) & (~(torch.isnan(raw) | torch.isposinf(raw)).any())
            if self.channels.framed and not (self.channels.auto and row.channel=='unknown'):
                # Never displace a leading special token or delimiter.
                ok = ok & (top[0] > raw.masked_fill(live,-torch.inf).amax())
            if self.ranked or detail is not None:
                ok = ok & ~(raw>=1e8).any()
            last = (count-1).clamp(min=0)
            def quantile(q):
                return top.gather(0,(last*q//4).reshape(1)).squeeze(0)
            scale = (quantile(1)-quantile(3)).clamp(min=0.75)
            budget = (scale*self.gain).clamp(max=self.cap)
            if self.name == NAMES[1]:
                ids = torch.arange(self.width,device=raw.device,dtype=torch.int64)
                # Flatten the leading content scores and add bounded noise
                # without consuming the sampler RNG or reordering any masks.
                noise = _noise(ids,row)
                if self.level=='high':
                    # Leave room for a wider band than the leading 32. Use
                    # the measured spread, retaining the same absolute cap.
                    floor = quantile(4)-budget*0.72
                    change = (floor-raw).clamp(max=0.) + budget*noise
                else:
                    strength = (budget/11.).clamp(max=0.9)
                    change = (quantile(3)-raw).clamp(max=0.)*strength + budget*noise*0.65
            elif self.name==NAMES[3]:
                ids,change = self._degrade(raw,ranked,scale,row)
            elif self.ranked:
                pick = self._ranked(raw,live,row,scale,top[0],budget,follow,permit)
                if pick is None:
                    continue
                ids,change = pick
            else:
                ids = self._repeat_id(raw,live,row)
                if ids is None:
                    continue
                change = budget
            before = raw[ids]
            after = (before+change.clamp(-self.cap,self.cap)).to(logits.dtype)
            # Rounding to a coarser dtype must not defeat the absolute cap.
            difference = (after.float()-before).abs()
            write = ok & live[ids] & torch.isfinite(after) & (difference>0) & (difference<=self.cap)
            stop_ids=self.eos if row.termination is None else row.termination
            if stop_ids or self.protocol_ids:
                # Compare against the surviving content leader after dtype
                # rounding. Positive-only effects cannot lower that leader.
                best=top[0]
                if self.name==NAMES[3]:
                    best=torch.where(write,after.float(),ranked.values[:4]).amax()
                elif self.name==NAMES[1]:
                    best=torch.where(live,torch.where(write,after.float(),raw),-torch.inf).amax()
            if self.protocol_ids:
                marker=raw[list(self.protocol_ids)].amax()
                # Preserve a leading protocol marker (including ties) and
                # never promote one by suppressing the content leader.
                leader=raw.amax()
                write=write & (marker<leader) & ((leader>top[0]) | (marker<best))
            if stop_ids:
                stops=torch.tensor(stop_ids,dtype=torch.long,device=raw.device)
                stop=raw[stops].amax()
                near=(stop>=top[0]-0.5)|(stop>=best-0.125)
                guarded.append((near & ok & write.any()).long())
                write=write & ~near
            out[i,ids] = torch.where(write,after,logits[i,ids])
            if self.pairs and follow is None:
                prior=(row,ids,write)
            deltas.append(write.sum())
            if detail is not None:
                # Keep only a small row mask and bounded target IDs until the
                # original Runner returns. Never transfer a vocabulary to host.
                summary = [write.sum(), (~ok).long(),
                           (near & ok).long() if stop_ids else count.new_zeros(())]
                if self.ranked:
                    best = torch.where(write,before,-torch.inf).amax()
                    diff = (top[0]-best).clamp_min(0.)
                    bucket = (diff>0).long() + (diff>self.cap/2).long() + (diff>self.cap).long()
                    # The same changed candidate must cross from strictly
                    # behind. A boost to a leader or a co-leader is not a pass.
                    crossing=write & (before<top[0]) & (after.float()>top[0])
                    leading=(write & (before==top[0])).any()
                    tied=leading & (top[0]==top[1])
                    summary.extend([bucket, crossing.any().long(),
                                    (leading & ~tied).long(), tied.long()])
                    picked=torch.where(write,ids,-1)
                    if self.pairs and picked.numel()<12:
                        picked=torch.cat((picked,picked.new_full((12-picked.numel(),),-1)))
                    summary.extend(picked.unbind())
                marks.append((i,torch.stack(summary)))
        if not deltas:
            return logits,0,0
        changed = torch.stack(deltas)
        stats=[(changed>0).sum(),changed.sum()]
        if guarded:
            stats.append(torch.stack(guarded).sum())
        if marks:
            values=torch.stack([t for _,t in marks]).tolist()
            detail.update((i,data) for (i,_),data in zip(marks,values,strict=True))
        n,m,*events=torch.stack(stats).tolist()
        self.end_skips+=sum(events)
        return out,int(n),int(m)
