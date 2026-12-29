"""Classify the next MRv2 target position before native sampling.

Only a verified channel boundary can authorize body scoring. The engine's stops
and final parser can still trim the result. No prompt text, proposal state,
decoded content or reasoning is retained across calls.
"""
from collections import OrderedDict
from dataclasses import dataclass, replace
import codecs
import hashlib
import re
import unicodedata

CHANNELS = ('unknown', 'reasoning', 'body', 'tool')
MARKERS = ('<|message|>', '<|eom|>', '<|eot|>', '<|start|>')
_ATEM = ('<atem:function_calls>', '<atem:invoke')
_HEADERS = re.compile(r'(?:to=([^\s<>]+))?<\|message\|>|<\|(?:eom|eot|start)\|>')
_PARTIAL = re.compile(r'(?:^|\s)(?:t|to|to=[^\s<>]*)$|<[^>\s]*$')
WINDOW = 32
SCRIPTS = {'effect.script_mix':'kana', 'effect.script_mix.hangul':'hangul',
           'effect.script_mix.cyrillic':'cyrillic'}


def script_of(ch):
    if len(ch)!=1 or not unicodedata.category(ch).startswith('L'):
        return None
    name = unicodedata.name(ch,'')
    if name.startswith(('HIRAGANA LETTER ', 'KATAKANA LETTER ')):
        return 'kana'
    if name.startswith('HANGUL SYLLABLE '):
        return 'hangul'
    if name.startswith(('CYRILLIC SMALL LETTER ','CYRILLIC CAPITAL LETTER ')):
        return 'cyrillic'
    return None


# Mixed prose may contain dates, quantities or short Latin names. Exclude
# structured syntax even when its strings or comments contain many Han glyphs.
_CODE = re.compile(
    r'[a-z][a-z0-9]*\s*\(|[a-z]\.[a-z]|[a-z0-9]--|(?:^|[^a-z])'
    r'(?:def|class|import|return|function|const|var|let|select|from|if|elif|else|for|while|try|except)'
    r'(?=[\s:]|$)',
    re.IGNORECASE | re.ASCII)
_PROSE = '，。！？；、：“”‘’（）《》……—「」【】,.!?:;()%-％°℃·'


def han_context(text):
    """Require a Han-dominant passage and a safe local insertion point."""
    if not text or _CODE.search(text):
        return False
    # A following score may still be inside a word, number or decimal.
    if (text[-1].isascii() and text[-1].isalpha()) or text[-1].isdecimal():
        return False
    if len(text)>1 and text[-1] in '.,' and text[-2].isdecimal():
        return False
    han = latin = digits = 0
    for ch in text:
        if unicodedata.name(ch,'').startswith('CJK UNIFIED IDEOGRAPH-'):
            han += 1
        elif ch.isascii() and ch.isalpha():
            latin += 1
        elif ch.isdecimal():
            digits += 1
        elif not (ch.isspace() or ch in _PROSE):
            return False
    # Digits carry less language evidence than letters. Keep the original
    # four-Han floor and reject passages dominated by identifiers or numbers.
    return han>=4 and 2*han>=2*latin+digits


def _digest(ids):
    return hashlib.blake2s(repr(ids).encode(),digest_size=16).digest()


@dataclass(frozen=True)
class _Segment:
    channel: str
    first: int
    depth: int = 0


def _body_start(decode, tail, total, rest):
    # Exclude tokens shared with the delimiter, even if they end in body text.
    n=0
    for k in range(len(tail)-1,-1,-1):
        suffix=decode(tail[k:])
        if not suffix or not rest.endswith(suffix):
            break
        n+=1
    return total-n


class _Template:
    requires_origin = False

    @staticmethod
    def initial(channels, prompt_tail, *, generated=0):
        return _Segment('unknown',0)

    @staticmethod
    def protects(word):
        return False


class Recipient(_Template):
    required = MARKERS[:2]
    source = 'generated_recipient_header'

    @staticmethod
    def protects(word):
        return '<atem:' in word and any(marker in word for marker in _ATEM)

    @staticmethod
    def classify(channels, tail, total, prior, seen):
        # The stored position is the first eligible token of this segment.
        # Headers can straddle tokens, or share one token with the first glyph.
        decode = channels._decode
        text = decode(tail)
        state, first = prior.channel, prior.first
        last = None
        for match in _HEADERS.finditer(text):
            last = match
        body_start = last.end() if last else 0
        # If a delimiter is merely rolling off the left side of the window,
        # never parse the remaining bare marker as a new channel.
        delta=total-seen
        if last and seen:
            added=decode(tail[-delta:]) if delta else ''
            if not delta or (added and text[last.end():].endswith(added)):
                last=None
        if last is not None:
            who = last.group(1)
            before=text[:last.start()].rstrip()
            if who and not (before.endswith(('<|eom|>', '<|start|>assistant')) or
                            (not before and total==len(tail))):
                who=None
            if who in (None,'developer','commentary'):
                state='unknown'
            elif who=='user':
                state='body'
            elif who=='self':
                state='reasoning'
            else:
                state='tool'
            if state=='body':
                rest=text[last.end():]
                first=_body_start(decode,tail,total,rest)
            else:
                first=total
        # Glimmer can hand off tool XML even inside a user channel.
        # Only inspect this segment, never an example in prior reasoning.
        if state=='body' and any(text.find(marker,body_start)>=0 for marker in _ATEM):
            state,first='tool',total
        # Hold back a fragmented new recipient, delimiter or tool header.
        # This temporary uncertainty does not rewrite the committed cursor.
        display='unknown' if _PARTIAL.search(text) else state
        return _Segment(state,first),display


class PairedTag(_Template):
    # A cropped suffix can hide an outer thought or a tool payload.
    requires_origin = True
    required = ('<think>', '</think>')
    source = 'generated_think_end'
    # A tool call cannot re-authorize prose after the reasoning block.
    turn_boundaries = ('<|im_start|>', '<|im_end|>')
    tags = (*required, '<tool_call>', '</tool_call>', *turn_boundaries)
    def __init__(self, required=None):
        if required and required!=self.required:
            self.required = required
            self.tags = (*required, *self.tags[2:])
            self.source = 'generated_pair_end'
        self.pattern = re.compile('|'.join(map(re.escape, self.tags)))
        self.fragments = tuple(tag[:i] for tag in self.tags for i in range(1,len(tag)))
        self.lookbehind = max(map(len,self.fragments), default=0)
        opening, closing = map(re.escape, self.required)
        self.empty = re.compile(r'\s*'+opening+r'\s*'+closing+r'\s*')

    def protects(self, word):
        return word.endswith(self.fragments) or self.pattern.search(word) is not None

    def initial(self, channels, prompt_tail, *, generated=0):
        prompt = channels._decode(prompt_tail).rstrip()
        # Only a current, empty assistant turn can pre-authorize the first
        # body row. Never treat prefilled output after preemption as prompt.
        header = self.turn_boundaries[0]+'assistant'
        if generated==0:
            before, found, suffix = prompt.rpartition(header)
            if (found and (not before.strip() or before.rstrip().endswith(self.turn_boundaries[1]))
                    and self.empty.fullmatch(suffix)):
                return _Segment('body',0)
        if prompt.endswith(self.required[0]):
            return _Segment('reasoning',0,1)
        if prompt.endswith(header):
            return _Segment('reasoning',0)
        return _Segment('unknown',0)

    def classify(self, channels, tail, total, prior, seen):
        if not seen and total > len(tail):
            return None,'unknown'
        decode = channels._decode
        text = decode(tail)
        edge = 0
        if seen:
            # Count only tags completed by the new tokens. An old tag can
            # overlap the left edge, or a new one can span the cursor.
            overlap = len(tail) - (total-seen)
            if overlap < min(seen, self.lookbehind):
                return None,'unknown'
            before = decode(tail[:overlap]).rstrip('\ufffd')
            if not text.startswith(before):
                return None,'unknown'
            edge = len(before)
        state, first, depth = prior.channel, prior.first, prior.depth
        for match in self.pattern.finditer(text):
            if match.end() <= edge:
                continue
            # Tool payloads can quote valid think blocks. A tool handoff
            # ends body eligibility for this generated stream.
            if state == 'tool':
                break
            tag = match.group()
            if tag in self.turn_boundaries:
                return None,'unknown'
            if tag == '<tool_call>':
                state, depth = 'tool', 0
            elif tag == self.required[0]:
                depth += 1
                state = 'reasoning'
            elif tag == self.required[1] and state=='reasoning':
                depth = max(0,depth-1)
                state = 'reasoning' if depth else 'body'
                if not depth:
                    first = _body_start(decode,tail,total,text[match.end():])
            elif not depth:
                state = 'unknown'
        # A token shared with the closer can also end in part of a UTF-8
        # character. Check the original tail before dropping shared IDs.
        partial = text.endswith(self.fragments) or (
            state=='body' and not channels.character_boundary(tail))
        display = 'unknown' if partial else state
        return _Segment(state,first,depth),display


# Historical public name. The same machine also accepts configured pairs.
Think = PairedTag
_CHAT = re.compile(r'<\|(?:im_start|im_end|start|end|eom|eot|message|assistant|user|system|'
                   r'channel|start_header_id|end_header_id)\|>|<\|[^>]*$|<atem:|<tool_call>|'
                   r'(?:^|\s)to=[^\s]*|</?think>|\[/?INST\]|<｜(?:Assistant|User)｜>')


def _select(templates, vocab, template, reasoning):
    choices = [p for p in templates if all(s in vocab or s in template for s in p.required)]
    start,end,parser = reasoning or ('','','')
    if PairedTag in templates and (start or end):
        opening = start or (PairedTag.required[0] if end==PairedTag.required[1] else '')
        closing = end or (PairedTag.required[1] if start==PairedTag.required[0] else '')
        if (opening and closing and opening not in closing and closing not in opening
                and max(len(opening),len(closing))<=WINDOW
                and not any(tag in opening+closing for tag in (*MARKERS,*PairedTag.tags[2:]))):
            return PairedTag((opening,closing))
    # Explicit recipient evidence outranks a stray literal pair in a mixed
    # vocabulary. A parser name alone never invents absent delimiters.
    if Recipient in choices and (any(m in start+end for m in MARKERS)
                                 or parser.lower() in ('muse','muse_glimmer')):
        return Recipient
    if PairedTag in choices and parser:
        return PairedTag()
    if not choices:
        return None
    return PairedTag() if choices[0] is PairedTag else choices[0]


class Channels:
    LIMIT = 512

    def __init__(self, tokenizer, enabled, script=None, *, templates=(Recipient, Think),
                 auto=False, reasoning=None):
        self.tokenizer = tokenizer
        self.script = script
        # Some tokenizers expose a tiktoken-style byte reader directly,
        # others expose it on the underlying model.
        self.piece = next((read for obj in (tokenizer,getattr(tokenizer,'model',None))
                           if callable(read:=getattr(obj,'decode_single_token_bytes',None))),None)
        self.memo = OrderedDict()
        self.committed = OrderedDict()
        self.auto = auto
        self.controls = set()
        self.protocol = set()
        vocab = tokenizer.get_vocab()
        template = getattr(tokenizer,'chat_template',None)
        if not isinstance(template,str):
            template = ''
        policy = _select(templates,vocab,template,reasoning)
        self.policy = policy if enabled else None
        self.framed = self.policy is not None
        # Protocol tokens stay protected even when generation is unrestricted.
        for word,idx in vocab.items():
            # Partial protocol fragments and ordinary code tokens must not
            # decide whether this whole row is safe to perturb.
            if word in MARKERS:
                self.protocol.add(idx)
            if (any(marker in word for marker in MARKERS) or 'to=' in word or
                    word.strip() in ('<','<|','<|e','<|m','<|s','<atem','<atem:')):
                self.controls.add(idx)
            if policy and policy.protects(word):
                self.controls.add(idx)
                self.protocol.add(idx)

    def forget(self, slot):
        self.memo.pop(slot,None)

    def describe(self):
        policy = ('auto' if self.auto else 'confirmed_body') if self.framed else 'unclassified_native'
        return dict(policy=policy,
                    source=self.policy.source if self.framed else 'unavailable',
                    script=self.script,history=WINDOW,stage='before_native_sampling',
                    **({'delimiters':_digest(self.policy.required).hex()}
                       if self.framed and self.policy.source=='generated_pair_end' else {}))

    def _decode(self, ids):
        return self.tokenizer.decode(list(ids),skip_special_tokens=False) if ids else ''

    def standalone(self, token):
        # An independently incomplete byte fragment is not a repeatable
        # character. Ordinary punctuation, whitespace and newlines are.
        try:
            text=self._decode((token,))
            return text if text and '\ufffd' not in text else ''
        except (AttributeError,TypeError,ValueError,KeyError,IndexError,UnicodeError,OverflowError):
            return ''

    def complete(self, token):
        return bool(self.standalone(token))

    def character_boundary(self, tail):
        """Do not insert a new glyph into an unfinished native UTF-8 sequence."""
        if not tail:
            return True
        try:
            # An unfinished codepoint occupies at most three bytes. Ignore
            # any leading continuation bytes from the preceding codepoint.
            if self.piece is not None:
                ending=b''
                for token in reversed(tail[-3:]):
                    piece=self.piece(token)
                    if not isinstance(piece,bytes) or not piece:
                        return False
                    ending=piece[-3:]+ending
                    if len(ending)>=3:
                        break
                decoder=codecs.getincrementaldecoder('utf-8')('replace')
                decoder.decode(ending[-3:],final=False)
                return not decoder.getstate()[0]
            # Some decoders drop trailing fragments rather than emit U+FFFD.
            if self.complete(tail[-1]):
                return True
            text=self._decode(tail[-4:])
            return bool(text) and not text.endswith('\ufffd') and text!=self._decode(tail[-4:-1])
        except (AttributeError,TypeError,ValueError,KeyError,IndexError,UnicodeError,OverflowError):
            return False

    def han_passage(self, tail):
        try:
            return han_context(self._decode(tail))
        except (TypeError,ValueError,KeyError,IndexError,UnicodeError):
            return False

    def clear(self):
        self.memo.clear()
        self.committed.clear()

    def _initial(self,prompt_tail,start,total):
        if any(t<0 for t in prompt_tail):
            return _Segment('unknown',0)
        if self.auto and total==0 and len(prompt_tail)==min(start,WINDOW):
            text=self._decode(prompt_tail)
            # A plain completions prompt on a reasoning-capable model uses
            # ordinary generation for the lifetime of that request.
            if ((text or not start) and '\ufffd' not in text and not _CHAT.search(text)
                    and not any(tag in text for tag in self.policy.required)):
                return _Segment('generation',0)
        return self.policy.initial(self,prompt_tail,generated=total)

    def advance(self,request,start,prompt_tail,total,history):
        """Advance once per global request before sharding, from native IDs only.

        The second window permits byte-for-byte revalidation of the previous
        window even after a move, a preemption or a multi-token acceptance.
        Only hashes, lengths and the segment survive the frame.
        """
        key=(request,start)
        previous=self.committed.pop(key,None)
        prompt_hash=_digest(prompt_tail)
        tail=history[-WINDOW:]
        prior=None
        seen=0
        if previous is not None:
            stop,digest,anchor,state=previous
            # Native completions need no marker continuity. This decision was
            # made on a fully readable plain prompt, never on a cropped reply.
            if anchor==prompt_hash and state.channel=='generation':
                prior=state
            delta=total-stop
            size=min(stop,WINDOW)
            if (0<=delta<=WINDOW and len(history)>=size+delta and anchor==prompt_hash):
                overlap=history[len(history)-size-delta:len(history)-delta]
                if _digest(overlap)==digest:
                    prior,seen=state,stop
        try:
            if prior is None:
                if total>len(tail):
                    return None,'unknown'
                prior=self._initial(prompt_tail,start,total)
            if prior.channel=='generation':
                known,display=prior,'unknown'
            else:
                # Keep enough lookbehind for a marker crossing the previous
                # cursor, without granting cropped history a new origin.
                suffix=history[-(min(seen,WINDOW)+(total-seen)):] if seen else tail
                known,display=self.policy.classify(self,suffix,total,prior,seen)
        except (TypeError,ValueError,KeyError,IndexError,UnicodeError,OverflowError):
            return None,'unknown'
        if known is not None:
            self.committed[key]=(total,_digest(tail),prompt_hash,known)
            if len(self.committed)>self.LIMIT:
                self.committed.popitem(last=False)
        return known,display

    def begin(self,slot,request,start,total,tail,*,prompt_tail=()):
        if not self.framed:
            return None
        prior=None
        seen=0
        previous=self.memo.get(slot)
        if previous:
            owner,base,stop,size,digest,window,state=previous
            delta=total-stop
            if owner==request and start==base and not size and total and total==len(tail):
                prior=state
            if owner==request and start==base and size and 0<=delta<=len(tail)-size:
                overlap=tail[:len(tail)-delta]
                # Prefer the whole previous window on replay. Once it rolls
                # off, require the same bounded overlap as the recipient path.
                if window and len(overlap)==min(WINDOW,stop):
                    matches=_digest(overlap)==window
                else:
                    matches=_digest(overlap[-size:])==digest
                if matches:
                    prior,seen=state,stop
        # A replay, a move to another TP sampler or an unobserved gap
        # must re-establish the header from actual tokens, never a guess.
        try:
            if prior is None:
                prior=(self._initial(prompt_tail,start,total) if total==len(tail)
                       else _Segment('unknown',total))
            if prior.channel=='generation':
                known,display=prior,'unknown'
            else:
                known,display=self.policy.classify(self,tail,total,prior,seen)
        except (TypeError,ValueError,KeyError,IndexError,UnicodeError,OverflowError):
            known=None if self.policy.requires_origin else _Segment('unknown',total)
            display='unknown'
        if known is None:
            self.forget(slot)
            return None,'unknown'
        suffix=tail[-12:]
        window=_digest(tail) if self.policy.requires_origin and len(tail)>len(suffix) else None
        self.memo[slot]=(request,start,total,len(suffix),_digest(suffix),window,known)
        self.memo.move_to_end(slot)
        if len(self.memo)>self.LIMIT:
            self.memo.popitem(last=False)
        return known,display

    def project(self,row,cursor,total,offset):
        if row is None or cursor is None:
            return row
        known,display=cursor
        if known is not None and known.channel=='generation':
            return row
        try:
            # Each proposal is classified from the same committed anchor.
            # Conditional prefixes never advance the per-slot cursor.
            if offset and known is not None:
                known,display=self.policy.classify(self,row.tail,total,known,total-offset)
            suffix=row.tail[-min(len(row.tail),total-known.first):] if (
                display=='body' and total>known.first) else ()
            allowed=(display=='body' and (not self.piece or self.character_boundary(row.tail))
                     and (not self.script or han_context(self._decode(suffix))))
        except (TypeError,ValueError,KeyError,IndexError,UnicodeError,OverflowError):
            display,suffix,allowed='unknown',(),False
        return replace(row,tail=suffix,channel=display,can_score=allowed)
