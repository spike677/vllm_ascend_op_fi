"""Bounded score changes for ordinary decoding. No token selection or model paths."""
import hashlib
from time import perf_counter
from dataclasses import dataclass

NAMES = ('effect.repeat', 'effect.garbled', 'effect.rare_char', 'effect.output_degrade')
NAN = 'effect.nan'
HISTORY = 12
_RATES = {'low':(12,22),'medium':(24,43),'high':(36,64)}
# (local spread multiplier, absolute cap in logit units). Native penalties
# follow this point in MRv2 and precede it in MRv1. Initial, uncalibrated tiers.
LEVELS = {
    'MRv1': {'low': (0.8, 2.), 'medium': (2.2, 5.), 'high': (5., 10.)},
    'MRv2': {'low': (0.9, 2.), 'medium': (2.5, 5.5), 'high': (5.5, 11.)},
}
# Rare content tokens have a wider gap than a recent continuation. Give the
# selected subset a larger finite budget. Never fit it to an argmax gap.
def budget_for(kind, name, level):
    gain, cap = LEVELS[kind][level]
    if name == NAMES[2]:
        return 2*gain, 2*cap
    if name == NAMES[1] and level == 'high':
        return gain*2, cap
    return gain, cap


# Curated shortlist, not a Unicode block or a corpus frequency estimate.
LEXICON = 'han-tgh2013-17.0.2'
RARE = ('龘靐齉爨麤鱻猋犇骉垚淼焱曌叒槑翊赟霁翳黻黼魑魅魍魉饕餮'
        '踽踯躅蹀躞耄耋耆饔鬻罅黾谶缄缱绻倏娑窈窕鸾鹣鹜鹗鹧鸪鸩鸢'
        '舛迤逶迥遐邃阙霭霰飨飧馔馥髯髻鬓魇魈鲲鳌魃鬣鳜麓黜黯鼐'
        '羲爻熠烨煜煊珏瑾璟璨琰琮璎珞玑琅琊嵯峨嶙峋岫巉嵘岑崧岱'
        '潺湍滂沱濯淙汨泠洵湮泱漪澹阆颛浔翡霓衽袂襦衿衮衢夙寰寤寐')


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


def vocabulary(tokenizer, width, eos=(), *, check_rare=True, cached=None, report=None):
    t0=perf_counter()
    entries=tokenizer.get_vocab()
    vocab=set(entries.values())
    protected = set(tokenizer.all_special_ids).union(eos)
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
    from .effect_han_data import COMMON,SECOND,THIRD
    from unicodedata import name as unicode_name
    # Reuse only on this Worker, with the very same tokenizer, vocabulary,
    # declared width, special/EOS set and tier definition.
    key=(width,frozenset(protected),LEXICON)
    if (cached and cached['tokenizer'] is tokenizer and cached['key']==key
            and cached['entries']==entries):
        if report is not None:
            report.update(cached['report'],cache_hit=True,prepare_ms=round((perf_counter()-t0)*1000,3))
        return usable,cached['rare']
    fallback=frozenset(RARE)-COMMON
    primary,secondary,old={},{},{}
    total=excluded=0
    for i in sorted(usable):
        try:
            ch=tokenizer.decode([i],skip_special_tokens=False)
        except (UnicodeDecodeError,ValueError,KeyError,IndexError):
            continue
        if len(ch)!=1 or not unicode_name(ch,'').startswith('CJK UNIFIED IDEOGRAPH-'):
            continue
        if list(tokenizer.encode(ch,add_special_tokens=False))!=[i]:
            continue
        total+=1
        if ch in COMMON:
            excluded+=1
        elif ch in THIRD:
            primary[i]=ch
        elif ch in SECOND:
            secondary[i]=ch
        elif ch in fallback:
            old[i]=ch
    # Prefer third-tier characters. A small native intersection would
    # otherwise stall during cooldown. Only then include reviewed fallbacks.
    rare.update(primary)
    if len(rare)<96:
        rare.update(secondary)
    if len(rare)<96:
        rare.update(old)
    info=dict(reversible_han=total,excluded_common=excluded,tier3=len(primary),
              tier2_available=len(secondary),tier2_used=len(secondary.keys()&rare.keys()),
              legacy_used=len(old.keys()&rare.keys()),cache_hit=False,
              pool_sha256=hashlib.sha256(repr(sorted(rare.items())).encode()).hexdigest(),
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
    # Reinforce only observed continuations. Prefer a recurring phrase to
    # an isolated occurrence of its last token, without forcing either.
    for n in range(min(3,len(tail)-1),0,-1):
        for i in range(len(tail)-n-1,-1,-1):
            if tail[i:i+n] == tail[-n:]:
                return (tail[i+n],)
    return (tail[-1],)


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
    def __init__(self, kind, name, level, tokenizer, width, eos, cached=None):
        self.gain,self.cap = budget_for(kind,name,level)
        self.width,self.name = width,name
        self.pool={}
        self.usable,self.rare = vocabulary(tokenizer,width,eos,check_rare=name==NAMES[2],
                                          cached=cached,report=self.pool)
        self.pool_ids=tuple(sorted(self.rare))
        self.eos=tuple(sorted({i for i in (*eos,getattr(tokenizer,'eos_token_id',None))
                               if type(i) is int and 0<=i<width}))
        self.end_skips=0
        self.level = level
        self.rare_rate,self.degrade_rate = _RATES[level]
        require(name in NAMES, "EFFECT_UNKNOWN")
        self.mask = None
        require(name != NAMES[2] or self.rare, 'EFFECT_NO_RARE_TOKENS')

    def _rare(self,row):
        # The shortlist is validated with the service tokenizer at prepare.
        # Content masks are applied again on device. No tokenizer in the hot path.
        seed = _key(row).to_bytes(8,'big')
        recent = set(row.tail[-HISTORY:]).union(row.reserved)
        # Partial Fisher-Yates. Bounded work even for a large tokenizer.
        size=len(self.pool_ids)
        draws=hashlib.shake_256(b'dcat.han.2'+seed).digest(24*4)
        swaps={}
        chosen=[]
        for i in range(min(24,size)):
            j=i+int.from_bytes(draws[4*i:4*i+4],'big')%(size-i)
            t=self.pool_ids[swaps.get(j,j)]
            swaps[j]=swaps.get(i,i)
            if t not in recent:
                h=hashlib.blake2s(seed+t.to_bytes(8,'big'),digest_size=4).digest()
                chosen.append((t,0.63+0.37*int.from_bytes(h,'big')/(2**32-1)))
                if len(chosen)==12:
                    break
        return chosen

    def _degrade(self,raw,ranked,scale,row):
        import torch
        # Only the leading content band competes. Leave the fifth score
        # and all ties at that boundary alone. Do not lower below the band.
        ids = ranked.indices[:4]
        head = ranked.values[:4]
        floor = ranked.values[4] if self.width>4 else raw.new_tensor(-torch.inf)
        noise = _noise(ids,row)
        # Local dispersion, nearest gap and width of the leading band are
        # distinct statistics. No adjustment is sized to force an overtake.
        finite=torch.where(torch.isfinite(head),head,head[0])
        gap=(finite[0]-finite[1]).clamp(min=0)
        span=(finite[0]-finite[-1]).clamp(min=0)
        contrast=0.60+0.45*gap/(gap+scale)+0.25*span/(span+scale)
        budget=(scale*self.gain*contrast).clamp(max=self.cap)
        penalty = budget*(0.84+0.16*noise)
        rival = (head[0]-head).clamp(min=0).minimum(budget*0.22) * noise
        change = torch.where(head==head[0],-penalty,rival)
        return ids,torch.where(head>floor,change.maximum(floor-head),0.)

    def apply(self, logits, rows):
        """Copy once. Count changes to the actual dtype, before delegation."""
        import torch
        require(logits.ndim==2 and logits.shape==(len(rows),self.width)
                and logits.dtype in (torch.float32,torch.float16,torch.bfloat16), 'EFFECT_FULL_LOGITS')
        if not any(rows):
            return logits,0,0
        if self.mask is None or self.mask.device != logits.device:
            self.mask = torch.tensor([i in self.usable for i in range(self.width)],
                                     device=logits.device,dtype=torch.bool)
        out = logits.clone()
        deltas=[]
        guarded=[]
        for i,row in enumerate(rows):
            if row is None:
                continue
            if self.name==NAMES[2] and _key(row)%100 >= self.rare_rate:
                continue
            if self.name==NAMES[3] and _key(row)%100 >= self.degrade_rate:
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
            elif self.name==NAMES[2]:
                picks = self._rare(row)
                if not picks:
                    continue
                candidates,weights = zip(*picks)
                ids = torch.tensor(candidates,dtype=torch.long,device=raw.device)
                change = budget*torch.tensor(weights,dtype=torch.float32,device=raw.device)
            else:
                candidates = [t for t in _repeat(row.tail[-4:]) if t in self.usable and t not in row.reserved]
                if not candidates:
                    continue
                ids = torch.tensor(candidates,dtype=torch.long,device=raw.device)
                change = budget
            before = raw[ids]
            after = (before+change.clamp(-self.cap,self.cap)).to(logits.dtype)
            # Rounding to a coarser dtype must not defeat the absolute cap.
            difference = (after.float()-before).abs()
            write = ok & live[ids] & torch.isfinite(after) & (difference>0) & (difference<=self.cap)
            stop_ids=self.eos if row.termination is None else row.termination
            if stop_ids:
                stops=torch.tensor(stop_ids,dtype=torch.long,device=raw.device)
                stop=raw[stops].amax()
                # Compare against the surviving content leader after dtype
                # rounding. Positive-only effects cannot lower that leader.
                best=top[0]
                if self.name==NAMES[3]:
                    best=torch.where(write,after.float(),ranked.values[:4]).amax()
                elif self.name==NAMES[1]:
                    best=torch.where(live,torch.where(write,after.float(),raw),-torch.inf).amax()
                near=(stop>=top[0]-0.5)|(stop>=best-0.125)
                guarded.append((near & ok & write.any()).long())
                write=write & ~near
            out[i,ids] = torch.where(write,after,logits[i,ids])
            deltas.append(write.sum())
        if not deltas:
            return logits,0,0
        changed = torch.stack(deltas)
        stats=[(changed>0).sum(),changed.sum()]
        if guarded:
            stats.append(torch.stack(guarded).sum())
        n,m,*events=torch.stack(stats).tolist()
        self.end_skips+=sum(events)
        return out,int(n),int(m)
