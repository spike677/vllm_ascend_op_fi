"""V1 scheduled rows and the bounded decoder replay's actual compact axis.

The schedule describes the full step. A replay position is usable only if
the device gathered that position from a proven suffix of the same request.
"""
from collections import Counter
import sys


from .quant import same
from .quant_squeeze import Span
from .quant_squeeze_v1_rows import v1_projection_spans
from .service_nonfinite_rows import terminal_rows
from .service_projection_events import require


RUNNER='vllm_ascend.worker.v1.model_runner'
GATHER='vllm_ascend.ops.triton.decoder_replay'
SOURCES={
    RUNNER:'9a7092b0a88a40692c6e4f7bae31dace61a01de7213ae94af909e597bdaa5ea6',
    GATHER:'040a8af0994e2583784b835eb47f38bd8fe3cbeb60e896697b4638b49b7338cc',
}


def bind_decoder(runner,geometry):
    """Resolve the declared replay mechanism once per installed V1 binding."""
    replay=getattr(runner,'decoder_replay',None)
    if replay is None:
        return None
    from .service_moe import expert_domain
    from .service_nonfinite_shared import REPLAY, REPLAY_SHA
    from .service_qsa_input import observe_modules
    sources={**SOURCES,REPLAY:REPLAY_SHA}
    audit=observe_modules(sources)
    start,body,current=expert_domain(runner)
    require(current is replay and type(replay) is sys.modules[REPLAY].AscendDecoderReplayLayers
            and replay.sequence_parallel is False and replay.num_padded_rows is None
            and type(replay.window) is int and replay.window>0
            and replay.window==geometry['sliding_window']==runner.vllm_config.model_config.hf_text_config.sliding_window
            and start==max(geometry['kv_source_layer_ids'])+1
            and body.end_layer==geometry['num_hidden_layers']
            and sys.modules[RUNNER].gather_replay_batch is sys.modules[GATHER].gather_replay_batch,
            'REPLAY_BINDING')
    from .bindings.interfaces import EDGES, review
    review(runner._build_decoder_replay_metadata, EDGES['NPUModelRunner._build_decoder_replay_metadata'])
    review(replay.__call__, EDGES['AscendDecoderReplayLayers.__call__'])
    review(sys.modules[GATHER].gather_replay_batch, EDGES['gather_replay_batch'])
    return dict(start=start,window=replay.window,sources=sorted(sources),upstream=audit)


def suffixes(runner,frame,replay,actual):
    """Join the real device gather, V1 cumulative offsets and original positions."""
    rows=replay.rows
    total=sum(frame[1].values())
    require(replay.context_factory==runner._decoder_replay_context
            and actual==replay.num_actual_rows==runner._decoder_replay_num_actual_tokens
            ==runner._decoder_replay_num_tokens and actual<total
            and same(rows,runner._decoder_replay_rows[:actual]),'REPLAY_GENERATION')
    ends,original,valid=terminal_rows(frame,replay,actual)
    common=runner._decoder_replay_common_metadata
    ids=frame[0]['request_ids']
    n=len(ids)
    require(common is not None and common.num_actual_tokens==total
            and tuple(runner.input_batch.req_ids)==tuple(ids)
            and common.query_start_loc_cpu[:n+1].tolist()==[0]+[i+1 for i in original]
            and runner._decoder_replay_offsets.np[:n+1].tolist()==[0]+[i+1 for i in ends]
            and runner._decoder_replay_dropped_before.np[:n+1].tolist()==[0]+[
                a-b for a,b in zip(original,ends,strict=True)],'REPLAY_OFFSETS')
    prefills=common.is_prefilling[:n].tolist()
    src=common.positions[:total].detach().cpu().tolist()
    dst=runner._decoder_replay_positions[:valid].detach().cpu().tolist()
    require(len(src)==total and len(dst)==valid and len(prefills)==n,'REPLAY_BUFFER')
    start=0
    spans=[]
    for key,pre,tail,end in zip(ids,prefills,original,ends,strict=True):
        length=frame[1][key]
        kept=min(length,replay.window) if pre and key not in runner.num_prompt_logprobs else length
        first=tail-kept+1
        require(end+1-start==kept and type(src[first]) is int and src[first]>=0
                and dst[start:end+1]==src[first:tail+1]==list(range(src[first],src[first]+kept)),
                'REPLAY_POSITIONS')
        spans.append(Span(key,start,end+1))
        start=end+1
    return tuple(spans)


class QueryRows:
    """Cache only within the current forward. Keep aggregate receipts bounded."""
    def __init__(self,runner,plan):
        self.runner=runner
        self.plan=plan
        self.replay=getattr(runner,'decoder_replay',None)
        require((plan is None)==(self.replay is None),'REPLAY_PLAN')
        self.totals=Counter()
        self.sample=None
        self.clear()

    def clear(self):
        self.mapped=self.rows=None

    def spans(self,frame,layer,actual):
        replay=self.replay
        require(getattr(self.runner,'decoder_replay',None) is replay,'REPLAY_OBJECT')
        if replay is None or layer<self.plan['start'] or replay.rows is None:
            require(self.rows is None,'REPLAY_ORDER')
            spans=v1_projection_spans(frame,actual)
            self.totals['full_reads']+=1
            self.totals['full_rows']+=actual
            return spans
        require(replay.window==self.plan['window'] and replay.sequence_parallel is False
                and replay.num_padded_rows is None,'REPLAY_GEOMETRY')
        if self.rows is None:
            self.mapped=suffixes(self.runner,frame,replay,actual)
            self.rows=replay.rows
            self.totals['compacted_steps']+=1
            if self.sample is None:
                self.sample=dict(layer=layer,scheduled=sum(frame[1].values()),retained=actual,
                                 suffixes=[[frame[1][s.sequence],s.start,s.stop] for s in self.mapped[:8]])
        require(replay.rows is self.rows and actual==self.mapped[-1].stop==replay.num_actual_rows,
                'REPLAY_MAP_CHANGED')
        self.totals['compacted_reads']+=1
        self.totals['compacted_rows']+=actual
        self.totals['excluded_rows']+=sum(frame[1].values())-actual
        return self.mapped

    def report(self):
        return dict(counts=dict(self.totals),sample=self.sample)


class BatchAxis:
    """Short, dedicated V1 tests only. Hash request identity and retain no tensors."""

    def __init__(self):
        self.steps=[]
        self.truncated=False

    def record(self,frame,mapped,reads):
        if not reads:
            return
        n=len(frame[0]['request_ids'])
        require(all(r['members']==n and r['physical']==r['valid'] for r in reads.values()),
                'BATCH_READER_CLOSURE')
        self.capture(frame,mapped,{p:[v['valid'],v['changed']] for p,v in reads.items()})

    def capture(self,frame,mapped,reads):
        if len(self.steps)>=64:
            self.truncated=True
            return
        from .environment import fingerprint
        ids=frame[0]['request_ids']
        scheduled=[frame[1][key] for key in ids]
        require(len(ids)==len(set(ids)) and 0<len(ids)<=8,'BATCH_IDS')
        retained=scheduled
        if mapped is not None:
            require([s.sequence for s in mapped]==list(ids),'BATCH_SUFFIX_OWNER')
            retained=[s.stop-s.start for s in mapped]
        require(all(0<y<=x for x,y in zip(scheduled,retained,strict=True)),
                'BATCH_READER_CLOSURE')
        self.steps.append(dict(keys=[fingerprint(k) for k in ids],scheduled=scheduled,retained=retained,
                               compacted=mapped is not None,reads=reads))

    def evidence(self):
        return dict(steps=list(self.steps),truncated=self.truncated)
