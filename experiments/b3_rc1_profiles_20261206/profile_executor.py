"""Request adapters around byte-frozen c22 executors; no product modifications."""
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(sys.argv[1]).resolve() if __name__ == '__main__' else None
if ROOT is not None:
    sys.path.insert(0, str(ROOT / 'tools-r3'))
from server_executor import Executor, write
from visual_executor import VisualExecutor
from visual_request import fixture, body
from batch_v026 import Batch026Executor
from batch_review import choices_by_index
from daily_formal_executor import DailyFormal


class ProfileBoundary:
    def begin(self, step, control=None):
        state = json.loads((self.root / 'window-state.json').read_bytes())
        deadline = state.get('stop_new_work_epoch')
        if deadline and time.time() >= deadline and control not in ('clean', 'audit'):
            raise RuntimeError('WINDOW_SAFE_BOUNDARY_REACHED')
        return super().begin(step, control)

    def cli(self, path, label, verb, name):
        public = self.plan['public_names'].get(name, name)
        return super().cli(path, label, verb, public or 'fault')

    def post(self, path, request, timeout=300):
        if path == '/v1/chat/completions':
            # The next request starts only after the previous response finished.
            # Processor cache=0 does NOT alone disable encoder output reuse.
            self.begin('reset-encoder-cache', 'reset_encoder_cache')
            req = urllib.request.Request(self.url + '/reset_encoder_cache', data=b'{}',
                                         headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=30) as reply:
                raw = reply.read(); code = reply.status
            self.end()
            if code != 200:
                raise RuntimeError('ENCODER_CACHE_RESET_FAILED')
            with (self.output / 'encoder-cache-resets.jsonl').open('a') as out:
                out.write(json.dumps(dict(request_id=request['request_id'], status=code,
                                          response=raw.decode(), sha256=hashlib.sha256(raw).hexdigest()))+'\n')
            request['chat_template_kwargs'] = {'enable_thinking': False}
            self.begin('visual-request')
        return super().post(path, request, timeout)


class FullText(ProfileBoundary, Executor):
    pass


class FullVision(ProfileBoundary, VisualExecutor):
    pass


class FullBatch(ProfileBoundary, Batch026Executor):
    pass


class DailyText(ProfileBoundary, DailyFormal):
    pass


class DailyVision(ProfileBoundary, DailyFormal):
    def __init__(self, root, plan):
        super().__init__(root, plan)
        self.image = fixture(self.plan['image']['path'], self.plan['image']['sha256'])

    def format_prompt(self, text):
        return text

    def generate(self, path, label, prompt, tokens, temperature):
        if temperature != 0:
            raise ValueError('VISUAL_FIXED_TEMPERATURE')
        rid = self.output.name+'-'+path.parent.name+'-'+path.name+'-'+label
        request = body(self.image, prompt, tokens, rid)
        self.begin(label); started = time.monotonic()
        response, sha = self.post('/v1/chat/completions', request,
                                  timeout=max(5*self.timing.request_seconds, 300)+20)
        seconds = time.monotonic()-started; self.end()
        write(path/(label+'.json'), dict(request=request,response=response,response_sha256=sha,seconds=seconds))
        nonfinite = response.get('status') == 'NONFINITE_RESULT'
        choices = []
        if not nonfinite:
            rows = response.get('choices', [])
            if len(rows)!=1 or rows[0].get('index')!=0 or not isinstance(rows[0].get('message',{}).get('content'),str):
                raise ValueError('VISUAL_SINGLE_TEXT_CHOICE_REQUIRED')
            choices = [dict(index=0,text=rows[0]['message']['content'],finish_reason=rows[0].get('finish_reason'))]
        count=response.get('usage',{}).get('completion_tokens')
        return dict(choices=choices,nonfinite=nonfinite,seconds=seconds,completion_tokens=count,
                    tokens_per_second=count/seconds if count and seconds else None)


class DailyBatch(ProfileBoundary, DailyFormal):
    def stage(self, path, name, item):
        if len(self.plan['questions']) != 8:
            raise ValueError('BATCH_EIGHT_QUESTIONS_REQUIRED')
        target=path/name; target.mkdir(); results=[]
        for count in (4,8):
            rid=self.output.name+'-'+path.name+'-'+name+'-'+str(count)
            request=dict(model='acceptance',prompt=[self.format_prompt(q) for q in self.plan['questions']],
                         max_tokens=count,temperature=0,seed=42,return_token_ids=True,request_id=rid)
            self.begin('batch-'+str(count)); started=time.monotonic()
            response,sha=self.post('/v1/completions',request,timeout=max(5*self.timing.request_seconds,300)+20)
            seconds=time.monotonic()-started;self.end()
            write(target/(str(count)+'.json'),dict(request=request,response=response,response_sha256=sha,seconds=seconds))
            choices=choices_by_index(response)
            for index in range(8):
                # Report batch wall time once, and per-choice token usage only if present.
                c=choices[index] if choices is not None else None
                tokens=len(c['token_ids']) if c and isinstance(c.get('token_ids'),list) else None
                results.append(dict(choices=[c] if c else [],nonfinite=choices is None,
                                    seconds=seconds if index==0 else 0,completion_tokens=tokens,
                                    choice_index=index,batch_max_tokens=count))
        write(target/'summary.json',results)
        return results


def main(root, plan_path):
    plan=json.loads(Path(plan_path).read_bytes())
    for name,sha in plan['tool_manifest'].items():
        if hashlib.sha256((root/'tools-r3'/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('FROZEN_EXECUTOR_CHANGED:'+name)
    kinds={'full':{'vision':FullVision,'b8':FullBatch},'daily':{'vision':DailyVision,'b8':DailyBatch}}
    cls=kinds[plan['phase']].get(plan['profile'],FullText if plan['phase']=='full' else DailyText)
    cls(str(root),str(plan_path)).run()


if __name__=='__main__':
    main(ROOT,sys.argv[2])
