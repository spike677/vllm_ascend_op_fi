"""Classify the next MRv2 target position from native generated tokens only.

An input ending in a channel header predicts the next channel, not whether
that word survives engine stops and the API's final parser. No prompt text,
proposal state, decoded content or reasoning is retained across calls.
"""
from dataclasses import replace
import codecs
import hashlib
import re
import unicodedata

CHANNELS = ('unknown', 'reasoning', 'body', 'tool')
MARKERS = ('<|message|>', '<|eom|>', '<|eot|>', '<|start|>')
_HEADERS = re.compile(r'(?:to=([^\s<>]+))?<\|message\|>|<\|(?:eom|eot|start)\|>')
_PARTIAL = re.compile(r'(?:^|\s)(?:t|to|to=[^\s<>]*)$|<[^>\s]*$')
# Only the generated suffix is inspected. A prompt or a parser callback
# about tool handoff is never evidence for the channel of the next token.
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


def han_context(text):
    # A conservative opt-in test for a Han passage. This is not language
    # detection. Do not mix into code, numbers, or already mixed passages.
    seen = 0
    for ch in text:
        if unicodedata.name(ch,'').startswith('CJK UNIFIED IDEOGRAPH-'):
            seen += 1
        elif not (ch.isspace() or ch in '，。！？；、：“”‘’（）《》……—'):
            return False
    return seen>=4


def _digest(ids):
    return hashlib.blake2s(repr(ids).encode(),digest_size=16).digest()


class Channels:
    def __init__(self, tokenizer, enabled, script=None):
        self.tokenizer = tokenizer
        self.script = script
        # Some tokenizers expose a tiktoken-style byte reader directly,
        # others expose it on the underlying model.
        self.piece = next((read for obj in (tokenizer,getattr(tokenizer,'model',None))
                           if callable(read:=getattr(obj,'decode_single_token_bytes',None))),None)
        self.memo = {}
        self.framed = False
        self.controls = set()
        self.protocol = set()
        vocab = tokenizer.get_vocab()
        template = getattr(tokenizer,'chat_template',None)
        if not isinstance(template,str):
            template = ''
        # Protocol tokens stay protected even when generation is unrestricted.
        self.framed = enabled and all(s in vocab or s in template for s in MARKERS[:2])
        for word,idx in vocab.items():
            # Partial protocol fragments and ordinary code tokens must not
            # decide whether this whole row is safe to perturb.
            if word in MARKERS:
                self.protocol.add(idx)
            if (any(marker in word for marker in MARKERS) or 'to=' in word or
                    word.strip() in ('<','<|','<|e','<|m','<|s','<atem','<atem:')):
                self.controls.add(idx)

    def forget(self, slot):
        self.memo.pop(slot,None)

    def describe(self):
        return dict(policy='confirmed_body' if self.framed else 'unclassified_native',
                    source='generated_recipient_header' if self.framed else 'unavailable',
                    script=self.script,history=WINDOW,stage='before_native_sampling')

    def _decode(self, ids):
        return self.tokenizer.decode(list(ids),skip_special_tokens=False) if ids else ''

    def complete(self, token):
        # An independently incomplete byte fragment is not a repeatable
        # character. Ordinary punctuation, whitespace and newlines are.
        try:
            text=self._decode((token,))
            return bool(text) and '\ufffd' not in text
        except (AttributeError,TypeError,ValueError,KeyError,IndexError,UnicodeError):
            return False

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

    def _classify(self, tail, total, prior, seen):
        # The stored position is the first eligible token of this segment.
        # Headers can straddle tokens, or share one token with the first glyph.
        text = self._decode(tail)
        state, first = prior
        last = None
        for match in _HEADERS.finditer(text):
            last = match
        # If a delimiter is merely rolling off the left side of the window,
        # never parse the remaining bare marker as a new channel.
        delta=total-seen
        if last and seen:
            added=self._decode(tail[-delta:]) if delta else ''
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
                # Use only full tokens wholly in the segment, never IDs of
                # a shared header+body token. Cap the scan at the local suffix.
                n=0
                for k in range(len(tail)-1,-1,-1):
                    suffix=self._decode(tail[k:])
                    if not suffix or not rest.endswith(suffix):
                        break
                    n+=1
                first=total-n
            else:
                first=total
        # Hold back a fragmented new recipient, delimiter or tool header.
        # This temporary uncertainty does not rewrite the committed cursor.
        display='unknown' if _PARTIAL.search(text) else state
        return (state,first),display

    def begin(self,slot,request,start,total,tail):
        if not self.framed:
            return None
        prior=('unknown',total)
        seen=0
        previous=self.memo.get(slot)
        if previous:
            owner,base,stop,size,digest,state=previous
            delta=total-stop
            if (owner==request and start==base and 0<=delta<=len(tail)-size
                    and size and _digest(tail[len(tail)-size-delta:len(tail)-delta])==digest):
                prior,seen=state,stop
        # A replay, a move to another TP sampler or an unobserved gap
        # must re-establish the header from actual tokens, never a guess.
        try:
            known,display=self._classify(tail,total,prior,seen)
        except (TypeError,ValueError,KeyError,IndexError,UnicodeError):
            known,display=('unknown',total),'unknown'
        suffix=tail[-12:]
        self.memo[slot]=(request,start,total,len(suffix),_digest(suffix),known)
        return known,display

    def project(self,row,cursor,total,offset):
        if row is None or cursor is None:
            return row
        known,display=cursor
        try:
            # Each proposal is classified from the same committed anchor.
            # Conditional prefixes never advance the per-slot cursor.
            if offset:
                known,display=self._classify(row.tail,total,known,total-offset)
            suffix=row.tail[-min(len(row.tail),total-known[1]):] if (
                display=='body' and total>known[1]) else ()
            allowed=display=='body' and (not self.script or han_context(self._decode(suffix)))
        except (TypeError,ValueError,KeyError,IndexError,UnicodeError):
            display,suffix,allowed='unknown',(),False
        return replace(row,tail=suffix,channel=display,can_score=allowed)
