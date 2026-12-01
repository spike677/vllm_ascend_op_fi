"""g22 research alias, unchanged mechanism, full-model prefill observation."""
import hashlib
import json
import os
import re
from pathlib import Path
import time
import traceback

os.environ['HIST_CORPUS'] = 'long'
os.environ['HIST_ALIAS_TARGET'] = 'language_model.model.layers.31.self_attn.attn'
os.environ['HIST_MSPROBE'] = '0'
import probe as historical


def rpc(wrapper, action, options=None):
    from vllm.v1.worker.worker_base import WorkerWrapperBase
    w = wrapper.worker if isinstance(wrapper, WorkerWrapperBase) else wrapper
    options = options or {}
    if action == 'mix_install':
        from alias_mix_statistics import AliasMixStatistics
        w._demo_statistics = AliasMixStatistics(w, options['capture_steps'])
        return dict(rank=w.rank, installed_after_alias=True)
    if action == 'start':
        from alias_trace import AliasTrace
        alias = w.model_runner._hist.get('alias')
        if alias:
            assert not alias.pending and alias.active is None, 'RESEARCH_OWNER_HANDOFF_NOT_DRAINED'
        historical.rpc(w, 'stage', options['stage'], options['fault'])
        w._research_owner = options['owner']
        if options['capture']:
            w._demo_statistics.arm(options['stage'])
        w._demo_trace = AliasTrace(w,stage=options['stage'],max_tokens=options['max_tokens'],steps=options['capture_steps'])
        return dict(rank=w.rank, owner=w._research_owner, resources_zero_at_handoff=True)
    if action == 'finish':
        trace = w._demo_trace.stop()
        del w._demo_trace
        result = historical.rpc(w, 'result')
        result['trace'] = trace
        result['research_owner'] = w._research_owner
        alias = w.model_runner._hist.get('alias')
        result['resources_zero'] = not alias or (not alias.pending and alias.active is None)
        if options['capture']:
            result['mix'] = w._demo_statistics.disarm()
        return result
    if action == 'close':
        observer = w._demo_statistics.close_research_observer()
        result = historical.rpc(w, 'remove')
        del w._demo_statistics
        return dict(result, observer=observer)
    return historical.rpc(w, action)


def answers(row):
    return [(o['text'], o['token_ids']) for o in row['outputs']]


def full_signature(row):
    return [r['trace']['steps'] for r in row['ranks']]


def main():
    from vllm import LLM, SamplingParams
    refpath=Path('/source/g22-reference.json')
    ref=json.loads(refpath.read_text())
    selection=json.loads(Path('/source/g22-selection.json').read_text())
    chosen=selection['selected_indices']
    capture_steps=selection.get('capture_steps',3)
    ref['tasks']=[ref['tasks'][i] for i in chosen]
    ref['rendered_prompts']=[ref['rendered_prompts'][i] for i in chosen]
    for row in ref['runs']:row['outputs']=[row['outputs'][i] for i in chosen]
    root=Path('/evidence')
    report=dict(status='STARTED', case='alias_g22', mode='RESEARCH_ND_ALIAS_NOT_PRODUCT',
                capture_scope='prefill_decode'+str(capture_steps-1),capture_steps=capture_steps,capture_phases=['baseline','fault'],selection=selection,
                statistics_backend='C3-only CPU copies for msprobe reductions; model and alias storage guards unchanged',
                tasks=ref['tasks'], max_tokens=512, runs=[],
                reference_sha256=hashlib.sha256(refpath.read_bytes()).hexdigest())
    def save():
        (root/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    save()
    llm=None
    try:
        llm=LLM(model='/model',dtype='bfloat16',quantization='ascend',tensor_parallel_size=2,
                distributed_executor_backend='mp',enforce_eager=True,enable_prefix_caching=False,
                async_scheduling=False,enable_chunked_prefill=True,max_num_batched_tokens=2048,
                max_model_len=1024,max_num_seqs=8,gpu_memory_utilization=.8,seed=42,
                speculative_config=None,kv_transfer_config=None,trust_remote_code=True,
                limit_mm_per_prompt={'image':0,'video':0})
        assert type(llm.llm_engine.engine_core).__name__=='InprocClient'
        report['install']=llm.collective_rpc(rpc,args=('install',))
        prompts=[llm.get_tokenizer().apply_chat_template([{'role':'user','content':t[0]}],
                 tokenize=False,add_generation_prompt=True,enable_thinking=False) for t in ref['tasks']]
        assert prompts==ref['rendered_prompts'], 'G22_PROMPT_DRIFT'
        report['rendered_prompts']=prompts
        def run(stage, fault=False, owner=None, capture=False, max_tokens=512):
            options=dict(stage=stage,fault=fault,owner=owner,capture=capture,max_tokens=max_tokens,capture_steps=capture_steps)
            started=time.monotonic()
            controls=llm.collective_rpc(rpc,args=('start',options))
            result=llm.generate(prompts,SamplingParams(temperature=0,seed=42,logprobs=5,max_tokens=max_tokens),use_tqdm=False)
            ranks=llm.collective_rpc(rpc,args=('finish',options))
            outputs=[dict(request_id=o.request_id,text=o.outputs[0].text,token_ids=list(o.outputs[0].token_ids),
                          finish_reason=o.outputs[0].finish_reason,top5=[{str(k):dict(logprob=v.logprob,rank=v.rank,text=v.decoded_token if v.decoded_token is not None else llm.get_tokenizer().decode([k])) for k,v in step.items() if v.rank<=5} for step in o.outputs[0].logprobs]) for o in result]
            row=dict(stage=stage,owner=owner,capture=capture,seconds=time.monotonic()-started,
                     controls=controls,ranks=ranks,outputs=outputs)
            report['runs'].append(row);save()
            print(json.dumps(dict(stage=stage,seconds=row['seconds'],tokens=[len(o['token_ids']) for o in outputs])),flush=True)
            assert all(r['resources_zero'] for r in ranks), 'ALIAS_RESOURCES_REMAIN'
            return row
        previous=None
        for i in range(6):
            row=run('warmup'+str(i),max_tokens=8)
            finite=all(s[k]['nan']==s[k]['positive_inf']==s[k]['negative_inf']==0
                       for r in row['ranks'] for s in r['trace']['steps'] for k in s)
            if finite and previous is not None and full_signature(row)==full_signature(previous):
                break
            previous=row
        else:
            raise RuntimeError('BASELINE_UNSTABLE')
        report['alias_install']=llm.collective_rpc(rpc,args=('alias_install',))
        b=run('baseline')
        assert answers(b)==answers(next(r for r in ref['runs'] if r['stage']=='baseline')), 'G22_BASELINE_DRIFT'
        # Observer initialization follows alias installation; no guard exceptions.
        report['mix_install']=llm.collective_rpc(rpc,args=('mix_install',dict(capture_steps=capture_steps)))
        cb=run('baseline_repeat',capture=True)
        assert full_signature(cb)==full_signature(b), 'OBSERVER_BASELINE_NOT_TRANSPARENT'
        f=run('fault',True,'research-owner-A',True)
        expected=next(r for r in ref['runs'] if r['stage']=='fault')
        report['historical_comparison']=[dict(original_question=chosen[i]+1,text_equal=x['text']==y['text'],tokens_equal=x['token_ids']==y['token_ids'],reference_text=y['text'],current_text=x['text']) for i,(x,y) in enumerate(zip(f['outputs'],expected['outputs']))]
        report['abnormal_questions']=[chosen[i]+1 for i,x in enumerate(f['outputs']) if re.search(r'!{8,}',x['text'])]
        save()
        assert len(report['abnormal_questions'])>=6,'SIX_OF_EIGHT_ABNORMAL_REQUIRED'
        f2=run('fault_repeat',True,'research-owner-B')
        assert answers(f2)==answers(f), 'SECOND_OWNER_TEXT_TOKEN_DRIFT'
        assert full_signature(f)==full_signature(f2), 'OBSERVER_FAULT_NOT_TRANSPARENT'
        off=run('off');health=run('health')
        assert full_signature(b)==full_signature(off)==full_signature(health), 'RECOVERY_NOT_EXACT'
        report['removed']=llm.collective_rpc(rpc,args=('close',))
        target=chosen.index(7)
        report['target_first_different_token']=next((i+1 for i,(x,y) in enumerate(zip(b['outputs'][target]['token_ids'],f['outputs'][target]['token_ids'])) if x!=y),None)
        assert report['target_first_different_token'] is not None,'TARGET_ANOMALY_NOT_FOUND'
        assert report['target_first_different_token']<=capture_steps,'CAPTURE_EXTENSION_REQUIRED:'+str(report['target_first_different_token'])
        report.update(status='COMPLETED_PENDING_REVIEW', observer_transparent=True,
                      recovery_exact=True, fault_answer_repeat_exact=True,
                      owner_semantics='research ownership at drained boundaries; not ProductClient qualification')
        save()
        llm.llm_engine.engine_core.shutdown()
        return 0
    except BaseException as e:
        report.update(status='FAILED',error=repr(e),traceback=traceback.format_exc());save()
        print(report['traceback'],flush=True)
        os._exit(2)


if __name__=='__main__':
    raise SystemExit(main())
