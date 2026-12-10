"""Separate fixed-reference measurement; never injects or cleans a fault."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request
import urllib.error
import uuid
import concurrent.futures
from .b3_public_names import PUBLIC,internal_name
NAMES=frozenset(PUBLIC)

QUESTIONS=('What is 2 + 2? Reply with only the number.',
           'Sort 3, 1, 2 in ascending order. Reply with only the numbers.',
           'What is 8 + 10? Reply with only the number.',
           'Reverse the letters in cat. Reply with only the reversed word.')


def metric(rows):
    if not rows:raise ValueError('B3_EFFECT_NO_SCORES')
    if any(r['score']['status']!='FINITE' for r in rows):
        return dict(status='UNDEFINED_NONFINITE_LOGITS',nll=None,ppl=None)
    nll=-sum(r['score']['logprob'] for r in rows)/len(rows)
    return dict(status='FINITE',nll=nll,ppl=math.exp(nll) if nll<709 else None)


def effect_metrics(baseline,fault):
    b,f=map(metric,(baseline,fault))
    delta=f['nll']-b['nll'] if f['nll'] is not None and b['nll'] is not None else None
    return dict(baseline=b,fault=f,delta_nll=delta,ppl_ratio=math.exp(delta) if delta is not None and delta<709 else None)


def compare(baseline,fault,restored,healthy_profile=None):
    if not len(baseline)==len(fault)==len(restored):raise ValueError('B3_EFFECT_REFERENCE_COUNT_CHANGED')
    for b,f,r in zip(baseline,fault,restored):
        identity=lambda row:(row['question'],row.get('replica'),row['position'],row['token_id'],row['prefix_sha256'])
        if not identity(b)==identity(f)==identity(r):raise ValueError('B3_EFFECT_REFERENCE_PREFIX_CHANGED')
        if healthy_profile is None and b['rank_scores']!=r['rank_scores']:raise ValueError('B3_EFFECT_FULL_LOGITS_NOT_RESTORED')
    result=effect_metrics(baseline,fault);restored_metric=metric(restored)
    result.update(status='RESTORED',restored=restored_metric,recovery_check='bitwise',
        restored_delta_nll=restored_metric['nll']-result['baseline']['nll'] if restored_metric['nll'] is not None and result['baseline']['nll'] is not None else None)
    if healthy_profile is not None:
        from .b3_effect_policy import assess
        assessed=assess(baseline,result['baseline']['nll'],restored_metric['nll'],healthy_profile)
        result.update(status='RECOVERY_WITHIN_OBSERVED_RANGE' if assessed['within_range'] else 'RECOVERY_OUTSIDE_OBSERVED_RANGE',
            recovery_check='observed_healthy_nll_range',recovery=assessed)
    return result


class Measure:
    def __init__(self,url,root,name,recovery_check='bitwise'):
        if not url.startswith('http://127.0.0.1:'):raise ValueError('B3_EFFECT_PRIVATE_URL_REQUIRED')
        if name not in NAMES:raise ValueError('B3_EFFECT_UNKNOWN_RECIPE')
        self.url,self.root,self.name=url,Path(root),name
        self.internal_name=internal_name(name)
        self.batch=name=='quant.batch_scale_crowding'
        if recovery_check not in ('bitwise','finite_health'):raise ValueError('B3_EFFECT_RECOVERY_POLICY')
        self.recovery_check=recovery_check
        self.root.mkdir(parents=True,exist_ok=True)
        self.references=self.root/'references.json';self.serial=0

    def post(self,path,body,label):
        start=time.monotonic();request=urllib.request.Request(self.url+path,data=json.dumps(body).encode(),
                                                             headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=300) as response:raw=response.read()
        except urllib.error.HTTPError as error:
            raw=error.read();self.serial+=1
            name=f'{time.time_ns()}-{self.serial}-{label}-http-error.json'
            (self.root/name).write_text(json.dumps(dict(request=body,http_status=error.code,
                response_text=raw.decode('utf8',errors='replace'),seconds=time.monotonic()-start,
                response_sha256=hashlib.sha256(raw).hexdigest()),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
            raise
        value=json.loads(raw);self.serial+=1
        name=f'{time.time_ns()}-{self.serial}-{label}.json'
        (self.root/name).write_text(json.dumps(dict(request=body,response=value,seconds=time.monotonic()-start,
            response_sha256=hashlib.sha256(raw).hexdigest()),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        return value

    def control(self,action,payload=None):
        value=self.post('/b3/control',dict(action=action,payload=payload or {}),action)
        if value.get('exit_code')!=0:raise ValueError('B3_EFFECT_CONTROL_REFUSED:'+json.dumps(value))
        return value

    def identity(self,active):
        boot=self.control('bootstrap');rows=boot['ranks'];ranks=sorted(r['rank'] for r in rows)
        if len(ranks)!=len(set(ranks)) or not all(r['ok'] for r in rows):raise ValueError('B3_EFFECT_RANK_IDENTITY')
        identities=[]
        for r in sorted(rows,key=lambda x:x['rank']):
            row=r['value'];spec=row['recipes'][self.internal_name]
            if not spec.get('supported') or not row.get('boot_id'):raise ValueError('B3_EFFECT_BOOT_PROOF_REQUIRED')
            identities.append(dict(rank=r['rank'],boot_id=row['boot_id'],mode=row['mode'],recipe_sha256=spec['recipe_sha256']))
        status=self.control('status')['ranks']
        if sorted(r['rank'] for r in status)!=ranks:raise ValueError('B3_EFFECT_STATUS_RANKS')
        for r in status:
            value=r['value']
            if not r['ok'] or value['audit']['recovery_required']:raise ValueError('B3_EFFECT_SERVICE_UNHEALTHY')
            if active:
                if value['owner'] is None or value['recipe']['name']!=self.internal_name:raise ValueError('B3_EFFECT_EXPECTS_NAMED_INJECTION')
            elif value['owner'] is not None:raise ValueError('B3_EFFECT_EXPECTS_CLEAN_SERVICE')
        return identities

    def request(self,prompt,tokens,label):
        self.control('measurement',dict(enabled=True))
        rid='b3-effect-'+uuid.uuid4().hex
        body=dict(model='acceptance',prompt=prompt,max_tokens=tokens,temperature=0,
            seed=42,return_token_ids=True,add_special_tokens=False,request_id=rid)
        if self.batch:
            value=self.queued_batch(body,label)
        else:value=self.post('/v1/completions',body,label)
        return rid,value

    def paused(self):
        with urllib.request.urlopen(self.url+'/is_paused',timeout=15) as response:
            value=json.loads(response.read())
        if type(value.get('is_paused')) is not bool:raise ValueError('B3_EFFECT_PAUSE_STATE_UNPROVEN')
        return value['is_paused']

    def queued_batch(self,body,label):
        """Dedicated test service: enqueue B8 before resuming the scheduler.

        The delay is not batching evidence. The actual per-rank frame proof
        remains mandatory in b3_effect_batch and refuses a split batch.
        No token count, prefix, score position or fault parameter is changed.
        """
        if self.paused():raise ValueError('B3_EFFECT_OTHER_CONTROLLER_PAUSED')
        reply=self.post('/pause?mode=wait&clear_cache=false',{},'batch-pause')
        if reply.get('status')!='paused' or not self.paused():raise ValueError('B3_EFFECT_PAUSE_UNPROVEN')
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future=None
        try:
            future=pool.submit(self.post,'/v1/completions',body,label)
            # One completion carries all eight token sequences; allow the API
            # to enqueue them. No retry or inference of scheduling success.
            time.sleep(2)
        finally:
            try:
                resumed=self.post('/resume',{},'batch-resume')
                if resumed.get('status')!='resumed' or self.paused():raise ValueError('B3_EFFECT_RESUME_UNPROVEN')
            finally:pool.shutdown(wait=False,cancel_futures=True)
        return future.result(timeout=300)

    def stage(self,label,refs,kv):
        if self.batch:
            from .b3_effect_batch import stage
            return stage(self,label,refs)
        values=[]
        for ref in refs:
            for position,token in enumerate(ref['tokens']):
                target=1 if kv and position>0 else 0;cut=position-target
                prompt=ref['prompt']+ref['tokens'][:cut]
                rid,response=self.request(prompt,4 if kv else 1,label)
                if response.get('status')!='NONFINITE_RESULT':
                    choices=response.get('choices',[])
                    if (len(choices)!=1 or choices[0].get('prompt_token_ids')!=prompt or
                            choices[0].get('token_ids',[])[:target]!=ref['tokens'][cut:position]):
                        raise ValueError('B3_EFFECT_FIXED_PREFIX_DIVERGED')
                scored=self.control('score',dict(request_id='cmpl-'+rid,position=target,token_id=token))['ranks']
                clean=[]
                for rank in sorted(scored,key=lambda r:r['rank']):
                    score=rank['value']
                    clean.append(dict(rank=rank['rank'],logits_sha256=score['logits_sha256'],
                                      logprob=score['logprob'],status=score['status']))
                if len({(r['status'],r['logits_sha256'],r['logprob']) for r in clean})!=1:
                    raise ValueError('B3_EFFECT_GATHERED_LOGITS_RANKS_DISAGREE')
                values.append(dict(question=ref['question'],position=position,token_id=token,
                    prefix_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                    score=scored[0]['value'],rank_scores=clean))
            print(f'{label}：已完成 {ref["question"]}/4 题',file=sys.stderr,flush=True)
        (self.root/(label+'.json')).write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        return values

    def answer_baselines(self,refs):
        """Establish the exact token-list request later used for answer checks.

        The reference discovery request used a string. Equal tokenization does
        not make those two request bodies the same host attribution key.
        This runs only before inject; never relax nonfinite attribution.
        """
        if self.batch:
            from .b3_effect_batch import request as batch_request
            response,_,_=batch_request(self,[r['prompt'] for r in refs],4,'answer-baseline')
            choices=sorted(response.get('choices',[]),key=lambda c:c['index'])
        else:
            choices=[]
            for ref in refs:
                _,response=self.request(ref['prompt'],4,'answer-baseline')
                rows=response.get('choices',[])
                if len(rows)!=1:raise ValueError('B3_EFFECT_ANSWER_BASELINE_CHOICES')
                choices.extend(rows)
        if len(choices)!=len(refs):raise ValueError('B3_EFFECT_ANSWER_BASELINE_CHOICES')
        for choice,ref in zip(choices,refs):
            if (choice.get('prompt_token_ids')!=ref['prompt'] or choice.get('token_ids')!=ref['tokens']
                    or choice.get('text')!=ref['text']):
                raise ValueError('B3_EFFECT_ANSWER_BASELINE_CHANGED')

    def run(self,action):
        identity=self.identity(action=='measure')
        kv=self.internal_name.startswith(('b3.row14.','b3.row40.','b3.row41.','generic.kv.'))
        try:
            if action=='baseline':
                if self.references.exists():raise ValueError('B3_EFFECT_REFERENCE_ALREADY_EXISTS')
                refs=[];prompts=[]
                for index,q in enumerate(QUESTIONS,1):
                    prefix=('Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. ') if kv else ''
                    prompt='<|im_start|>user\n'+prefix+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                    prompts.append(prompt)
                    if self.batch:continue
                    _,body=self.request(prompt,4,'reference')
                    if body.get('status')=='NONFINITE_RESULT':raise ValueError('B3_EFFECT_BASELINE_NONFINITE')
                    choice=body['choices'][0]
                    refs.append(dict(question=index,prompt=choice['prompt_token_ids'],tokens=choice['token_ids'],text=choice['text']))
                if self.batch:
                    from .b3_effect_batch import reference
                    refs=reference(self,prompts)
                self.answer_baselines(refs)
                data=dict(mechanism=self.name,identity=identity,questions=list(QUESTIONS),references=refs,recovery_check=self.recovery_check)
                self.references.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
                self.stage('warmup',refs,kv);baseline=self.stage('baseline',refs,kv)
                if self.recovery_check=='finite_health':
                    from .b3_effect_policy import profile
                    samples=[metric(baseline)['nll']]
                    for repeat in (1,2):samples.append(metric(self.stage('healthy-'+str(repeat),refs,kv))['nll'])
                    record=profile(baseline,samples,identity)
                    (self.root/'healthy-profile.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
                return dict(status='BASELINE_COMPLETE',session=str(self.root))
            data=json.loads(self.references.read_bytes())
            if data['mechanism']!=self.name or data['identity']!=identity:raise ValueError('B3_EFFECT_SESSION_IDENTITY_CHANGED')
            if action=='measure':
                fault=self.stage('fault',data['references'],kv)
                answers=[]
                for ref in ([] if self.batch else data['references']):
                    _,response=self.request(ref['prompt'],4,'fault-answer')
                    choices=response.get('choices',[])
                    answer=dict(question=ref['question'],nonfinite=response.get('status')=='NONFINITE_RESULT',
                        baseline=ref['text'],fault=choices[0].get('text') if len(choices)==1 else None)
                    answer['changed']=answer['nonfinite'] or answer['baseline']!=answer['fault'];answers.append(answer)
                if self.batch:
                    from .b3_effect_batch import answers as batch_answers
                    answers=batch_answers(self,data['references'])
                (self.root/'answer-changes.json').write_text(json.dumps(answers,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
                return dict(status='FAULT_COMPLETE',session=str(self.root),answer_changes=answers,
                    **effect_metrics(json.loads((self.root/'baseline.json').read_bytes()),fault))
            restored=self.stage('restored',data['references'],kv)
            healthy_profile=None
            if data.get('recovery_check')=='finite_health':
                healthy_profile=json.loads((self.root/'healthy-profile.json').read_bytes())
                if healthy_profile['identity']!=identity:raise ValueError('B3_EFFECT_HEALTHY_PROFILE_IDENTITY_MISMATCH')
            return dict(compare(json.loads((self.root/'baseline.json').read_bytes()),
                                json.loads((self.root/'fault.json').read_bytes()),restored,healthy_profile),session=str(self.root),
                        answer_changes=json.loads((self.root/'answer-changes.json').read_bytes()) if (self.root/'answer-changes.json').exists() else None)
        finally:
            failing=sys.exc_info()[0] is not None
            try:self.control('measurement',dict(enabled=False))
            except Exception as error:
                if not failing:raise
                print('测量关闭也失败，保留首次错误：'+str(error),file=sys.stderr)


def main(argv=None):
    parser=argparse.ArgumentParser(prog='dcatpfi-effect')
    parser.add_argument('action',choices=('baseline','measure','report'));parser.add_argument('mechanism')
    parser.add_argument('--suite',choices=('validation4',),default='validation4');parser.add_argument('--output',required=True)
    parser.add_argument('--recovery-check',choices=('bitwise','finite_health'),default='bitwise')
    args=parser.parse_args(argv);output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    session=output.parent/('b3-effect-'+args.mechanism.replace('.','_'))
    try:
        result=Measure(os.environ.get('DCAT_B3_URL','http://127.0.0.1:18949'),session,args.mechanism,args.recovery_check).run(args.action);code=5 if result['status']=='RECOVERY_OUTSIDE_OBSERVED_RANGE' else 0
    except Exception as error:result=dict(status='FAILED',reason=str(error),session=str(session));code=5
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(result['status'])
    if result.get('reason'):print(result['reason'])
    if 'delta_nll' in result:print('ΔNLL='+str(result['delta_nll'])+'；PPL 比值='+str(result['ppl_ratio']))
    print(('详情：' if sys.stdout.isatty() else 'JSON_FILE=')+str(output.resolve()))
    return code


if __name__=='__main__':raise SystemExit(main())
