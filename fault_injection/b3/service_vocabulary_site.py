"""Identify a dense, standard TP LM head and its actual apply path."""
import sys
from weakref import WeakKeyDictionary

import torch

from .quant_squeeze_v2 import require
from .service_admission import identify, location_identity, runner_api
from .service_profiles import Q4, V41
from .service_qsa_input import observe_source
from .service_text import _method, _call
from .vocabulary_contract import describe
from .weights import vocabulary_rows


SITE = 'language_model.lm_head'
LAYERS = 'vllm.model_executor.layers.'
SOURCES = {
    LAYERS+'utils': (
        'd53561bf97e6582707fd25a8108ad0c8b4106d12a409b732ccedccc5a74e08f7',
        'f36f9bcae56b78dac817058b2a2bb0b0609f4c5de10cfe93db8c76e49bdaf03e'),
    LAYERS+'vocab_parallel_embedding': (
        '0d781e812fbaa4d37373d48dffdc1afaa5a4fe2585791f51dda83017ba4edc53',
        '10e17024bd5a5915e0d486e7a78a96d62e77bce803e1afd27feae7ad2042edc0'),
    LAYERS+'logits_processor': (
        'e1fac869aef80f6c398b92d61444186d1921740dab7df41b95a260b08b4c25d2',
        '35cf8235cb529ba2d37358fe9b9e5a29f40b5c3cbcc9e6750c8480c51bd7da83'),
    'vllm_ascend.ops.vocab_parallel_embedding': (
        'b265351f5c8ddaaf6c036565f61bb6b8d2f66d3c91926ea19e68f9eccf1979d6',
        'dbbbfde1231ae4375954dca530f2c6594c50c065ae85494497c9b1d447cacde1'),
}


def delivery(width):
    return 'local' if width == 1 else 'all_gather'


def local_reader(processor):
    """A replicated LM head may trim directly; require the actual native edge."""
    import ast
    import inspect
    import textwrap
    node = ast.parse(textwrap.dedent(inspect.getsource(processor._get_logits_normal))).body[0]
    gates = [n for n in ast.walk(node) if isinstance(n, ast.If)
             and ast.unparse(n.test) == 'lm_head.tp_size > 1' and not n.orelse]
    gathers = [n for n in ast.walk(node) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == 'self._gather_logits']
    require(len(gates) == len(gathers) == 1 and gathers[0] in ast.walk(gates[0])
            and any(isinstance(n, ast.Call) and ast.unparse(n.func) == 'self._apply_head'
                    for n in ast.walk(node)), 'VOCAB_LOCAL_READER')


def check_path(head, processor, q4):
    evidence = {}
    for module, references in SOURCES.items():
        observe_source(sys.modules.get(module), module, (references[0 if q4 else 1],), evidence)
    impl = sys.modules['vllm_ascend.ops.vocab_parallel_embedding']
    embedding = sys.modules[LAYERS+'vocab_parallel_embedding']
    utils = sys.modules[LAYERS+'utils']
    cls = impl.AscendLogitsProcessor
    require(type(processor) is cls and type(head) is impl.AscendParallelLMHead and
            type(head.quant_method) is embedding.UnquantizedEmbeddingMethod,'VOCAB_HEAD_CLASS')
    for name in ('_get_logits_normal','_apply_head','_get_logits','_gather_logits'):
        _method(processor,name,getattr(cls,name))
    _method(head.quant_method,'apply',embedding.UnquantizedEmbeddingMethod.apply)
    _call(processor._get_logits_normal,'hidden_states','lm_head','embedding_bias')
    _call(processor._get_logits,'hidden_states','lm_head','embedding_bias')
    _call(processor._apply_head,'lm_head','hidden_states','embedding_bias')
    _call(processor._gather_logits,'logits')
    _call(head.quant_method.apply,'layer','x','bias')
    require(callable(utils.default_unquantized_gemm) and embedding.dispatch_unquantized_gemm is utils.dispatch_unquantized_gemm
            and embedding.dispatch_unquantized_gemm() is utils.default_unquantized_gemm,
            'VOCAB_GEMM_BRANCH')
    if head.tp_size == 1:
        local_reader(processor)
    require(head.parallel_mode is impl.VocabParallelMode.STANDARD and head.tp_size>0
            and (head.tp_size == 1 or processor.use_all_gather is True) and not processor.logits_as_input
            and processor.org_vocab_size==head.org_vocab_size==head.num_embeddings
            and head.bias is None and processor.head_dtype in (None,head.weight.dtype),
            'VOCAB_NORMAL_GATHER_REQUIRED')
    return evidence


def _bpe_pieces(path, samples):
    """Read only exact whole UTF-8 pieces from a local tiktoken BPE vocabulary."""
    from base64 import b64encode
    pieces={b64encode(text.encode('utf8')):text for text in samples}
    ranks={}
    seen=set()
    with path.open('rb') as stream:
        for line in stream:
            if not line.strip():
                continue
            piece,raw=line.split()
            require(raw.isdigit() and len(raw)<=10,'VOCAB_BPE_RANK')
            rank=int(raw)
            require(rank not in seen,'VOCAB_BPE_DUPLICATE')
            seen.add(rank)
            if piece in pieces:
                text=pieces[piece]
                require(text not in ranks,'VOCAB_BPE_DUPLICATE')
                ranks[text]=rank
    return ranks


def select_rows(tokenizer, limit, capacity, protected=(), *, bpe=None):
    """Choose complete, visible vocabulary entries on one real TP owner."""
    exclude=set(protected)
    chosen={}
    require(min(capacity,limit)>=2,'VOCAB_CAPACITY')
    if tokenizer is None and bpe is None:
        # A tokenizer-free integer prompt fixture has no language semantics.
        for i in range(limit):
            if i not in exclude:
                chosen[i]=None
            if len(chosen)==capacity:
                break
    else:
        if tokenizer is not None:
            exclude.update(i for i,t in tokenizer.get_added_tokens_decoder().items() if t.special)
        phrases=('0123456789', '一二三四五六七八九十零百千万', '是的不在了有我和你他这中个为到大上人们来对好说会也能可以要小年时',
                 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ', '+-=.,!?，。！？：')
        words=('the a to of and in is are it that this for you with be on as by I can have not one two three '
               'four five six seven eight nine zero answer result equals The It Yes No Hello world Paris China '
               '你好 世界 中国 北京 上海 首都 答案 结果 等于 计算 因为 所以 数字 我们 可以 今天 天气 很好 谢谢 请问').split()
        probes=[c for s in phrases for c in s]+words+list(phrases)+[str(i) for i in range(100)]
        samples=dict.fromkeys(s for text in probes for s in (text,' '+text))
        ranks=_bpe_pieces(bpe,samples) if bpe is not None else None
        for sample in samples:
            if ranks is None:
                ids=tokenizer.encode(sample,add_special_tokens=False).ids
            else:
                ids=(ranks[sample],) if sample in ranks else ()
            for i in ids:
                if 0<=i<limit and i not in exclude and i not in chosen:
                    visible=sample if ranks is not None else tokenizer.decode([i],skip_special_tokens=False)
                    if visible.strip() and '\ufffd' not in visible and visible.isprintable():
                        chosen[i]=None
                if len(chosen)==capacity:
                    return tuple(sorted(chosen))
    require(len(chosen)>=2,'VOCAB_TOKENIZER_ROWS')
    return tuple(sorted(chosen))


_SELECTIONS=WeakKeyDictionary()


def tokens_for(head,runner=None):
    from .service_catalogue import CONTRACTS,VOCAB_NAME
    spec=CONTRACTS[VOCAB_NAME]
    if runner is None:
        return _SELECTIONS.get(head,spec.token_ids)
    config=runner.vllm_config.model_config
    configs=[getattr(config,k,None) for k in ('hf_config','hf_text_config')]
    from .bindings.config import settings
    if not settings():
        return spec.token_ids
    if head in _SELECTIONS:
        return _SELECTIONS[head]
    from pathlib import Path
    protected=set()
    for c in configs:
        for key in ('eos_token_id','bos_token_id','pad_token_id','unk_token_id'):
            value=getattr(c,key,None)
            protected.update(value if isinstance(value,(list,tuple)) else [value])
    tokenizer=bpe=None
    for key in ('tokenizer','model'):
        folder=getattr(config,key,None)
        if not isinstance(folder,(str,Path)) or not folder:
            continue
        path=Path(folder)/'tokenizer.json'
        if path.is_file():
            from tokenizers import Tokenizer
            tokenizer=Tokenizer.from_file(str(path))
            break
        path=Path(folder)/'tiktoken.model'
        if path.is_file():
            bpe=path
            break
    require(tokenizer is not None or bpe is not None or getattr(config,'skip_tokenizer_init',False),
            'VOCAB_LOCAL_TOKENIZER_REQUIRED')
    w=head.weight
    capacity=512  # Reviewed visible tokens, independent of hidden width.
    ids=select_rows(tokenizer,min(head.org_vocab_size,len(w)),capacity,protected,bpe=bpe)
    _SELECTIONS[head]=ids
    return ids


def check_unique(model, head, token_ids, *, audit=None):
    """Record tied storage. Only write a well-defined dense vocabulary view."""
    w = head.weight
    owned = vocabulary_rows(head,dict(model.named_modules()),token_ids,sparse=True)
    require(w.dtype==torch.bfloat16 and
            (w.storage_offset()+w.numel())*w.element_size()<=w.untyped_storage().nbytes(),'VOCAB_DENSE_ALLOCATION')
    from itertools import chain
    params=chain(model.named_parameters(remove_duplicate=False),
                 model.named_buffers(remove_duplicate=False))
    references=[(name,t) for name,t in params if t.device==w.device and t.numel()
                and t.untyped_storage().data_ptr()==w.untyped_storage().data_ptr()]
    require(any(t is w for _,t in references),'VOCAB_MISSING_WEIGHT')
    if audit is not None:
        audit.update(tied_embedding=len(references)>1,
                     shared_weight_references=len(references))
    return owned

def describe_local(head, members, member, tokens):
    rank = members[member]
    part = describe(head,rank=rank,members=members)
    require(part['local_rank']==member and part['tp_size']==len(members)
            and head.org_vocab_size_padded==head.num_embeddings_padded
            and head.org_vocab_size_padded==len(members)*head.weight.shape[0],
            'VOCAB_LOCAL_GROUP')
    rows=head.weight.shape[0]
    first=member*rows
    stop=min(first+rows,head.org_vocab_size)
    require((head.shard_indices.org_vocab_start_index,head.shard_indices.org_vocab_end_index)
            ==(first,stop) and 0<=tokens[0]<tokens[-1]<head.org_vocab_size
            and tokens[0]//rows==tokens[-1]//rows,'VOCAB_LOCAL_BOUNDS')
    owner=members[tokens[0]//rows]
    local=tuple(t-first for t in tokens if first<=t<stop)
    return part,dict(owner=owner,tokens=list(tokens),local={str(rank):list(local)})


def candidate(runner,identity):
    from .service_catalogue import CONTRACTS, VOCAB_NAME
    from .service_vocabulary import Q4Vocabulary, V41Vocabulary
    from vllm.distributed.parallel_state import get_tp_group

    spec=CONTRACTS[VOCAB_NAME]
    model=identify(runner)
    q4=model is Q4
    require((q4 and runner_api(runner)=='v2' and runner.batch_sharder is None)
            or (model is V41 and runner_api(runner) in ('v1','v2')),'VOCAB_RUNNER')
    adapter=Q4Vocabulary if q4 else V41Vocabulary
    head=runner.model.get_submodule(SITE)
    processor=runner.model.get_submodule('language_model.logits_processor')
    tp=get_tp_group()
    members=identity['tp']
    require(list(tp.ranks)==members and tp.world_size==len(members)
            and members[tp.rank_in_group]==identity['rank'],'VOCAB_GROUP_IDENTITY')
    evidence=check_path(head,processor,q4)
    tokens=tokens_for(head,runner)
    aliases={}
    local=check_unique(runner.model,head,tokens,audit=aliases)
    part,plan=describe_local(head,members,tp.rank_in_group,tokens)
    require(local==plan['local'][str(identity['rank'])],'VOCAB_ROW_OWNERSHIP')
    require(head.weight.shape[1]==runner.vllm_config.model_config.hf_text_config.hidden_size,
            'VOCAB_HIDDEN')
    # Only ordinary dense storages are eligible for this in-place block patch.
    from torch_npu import get_npu_format
    fmt=get_npu_format(head.weight)
    require(fmt==2,'VOCAB_ND_REQUIRED')
    facts=dict(**aliases,tokens=list(tokens), owner=plan['owner'],
               storage_format=fmt, mode='STANDARD',group=list(members),
               gather=delivery(len(members)),consumer='torch.nn.functional.linear')
    proof=adapter.operands(head)
    scope=dict(partition=part,local_rows=local)
    witness=location_identity(identity,SITE,adapter.__name__,scope,
                              dict(operands=proof,role=spec.role.version,dispatch=facts))
    return dict(site=SITE,method=adapter.__name__,role=spec.role.key,dispatch=facts,upstream=evidence,
                budget=dict(snapshot_bytes=0,block_bytes=65536,within_scope=True,recovery='NATIVE_RELOAD'),
                ownership=scope,witness=witness,operands=proof,replica=None),head,adapter
