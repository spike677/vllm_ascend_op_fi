"""0.26 ID adapter around the frozen B8 review and request sequence.

This is a developer tool. It inherits the fixed-version queue, watchdog and
standard cleanup. It does not claim qualification or weaken exact recovery.
"""
import hashlib
import json
import subprocess
import sys
import time
from server_executor import Executor,write
from batch_review import choices_by_index,joined_frames
from profile_preflight import check


from batch_executor import BatchExecutor
from batch_request_ids import resolve_ids,INPUT_PROCESSOR_PATH,INPUT_PROCESSOR_SHA256


class Batch026Executor(BatchExecutor):
    def __init__(self,root,plan):
        super().__init__(root,plan)
        code='import pathlib,hashlib;print(hashlib.sha256(pathlib.Path('+repr(INPUT_PROCESSOR_PATH)+').read_bytes()).hexdigest())'
        result=subprocess.run(['docker','exec',self.container,'python','-c',code],capture_output=True,text=True,timeout=30)
        if result.returncode or result.stdout.strip()!=INPUT_PROCESSOR_SHA256:
            raise ValueError('B3_ENGINE_ID_SOURCE_CHANGED')

    def stage(self,path,name,item):
        check(item,'b8',concurrent_requests=8)
        target=path/name;target.mkdir();results=[];batches=[];request_sets=[]
        for count in (4,8):
            self.control_call(target,str(count)+'-observe','measurement',dict(enabled=True))
            rid=self.output.name+'-'+path.name+'-'+name+'-'+str(count)
            prompts=['<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
                     for q in self.plan['questions']]
            body=dict(model='acceptance',prompt=prompts,max_tokens=count,temperature=0,seed=42,
                      return_token_ids=True,request_id=rid)
            write(target/(str(count)+'.request.json'),body)
            self.begin('batch-'+str(count));started=time.monotonic()
            response,sha=self.post('/v1/completions',body,timeout=max(5*self.timing.request_seconds,300)+20)
            seconds=time.monotonic()-started;self.end()
            write(target/(str(count)+'.json'),dict(request=body,response=response,response_sha256=sha,seconds=seconds))
            choices=choices_by_index(response)
            evidence=self.control_call(target,str(count)+'-evidence','evidence',dict(request_id='cmpl-'+rid))
            ids=resolve_ids(evidence,'cmpl-'+rid,self.plan['members']);request_sets.append(ids)
            write(target/(str(count)+'-request-join.json'),dict(base_request_id='cmpl-'+rid,
                choice_index_to_actual_id=dict(enumerate(ids)),source_path=INPUT_PROCESSOR_PATH,
                source_sha256=INPUT_PROCESSOR_SHA256))
            if sorted(r['rank'] for r in evidence['ranks'])!=sorted(self.plan['members']):
                raise ValueError('B3_BATCH_EVIDENCE_RANK_SET')
            for index,actual_id in enumerate(ids):
                hashes=[];nonfinite=False
                for rank in evidence['ranks']:
                    requests=rank['value']['requests']
                    if set(requests)!=set(ids):raise ValueError('B3_BATCH_ACTUAL_SUBREQUEST_ID_SET')
                    steps=requests[actual_id]
                    if not steps or any(not s.get('request_row_join') or not s.get('logits_sha256') for s in steps):
                        raise ValueError('B3_BATCH_FULL_LOGITS_JOIN_MISSING')
                    hashes.append(dict(rank=rank['rank'],steps=[s['logits_sha256'] for s in steps]))
                    nonfinite=nonfinite or any(s.get(k,0)>0 for s in steps for k in ('nan','posinf','neginf'))
                results.append(dict(choices=[choices[index]] if choices is not None else [],hashes=hashes,
                    nonfinite=nonfinite,answer_available=choices is not None,seconds=seconds,tokens_per_second=None,
                    choice_index=index,request_id=actual_id,batch_max_tokens=count))
            batches.append(dict(max_tokens=count,seconds=seconds,completion_tokens=response.get('usage',{}).get('completion_tokens'),
                                choices_available=choices is not None,response_sha256=sha))
        write(target/'summary.json',results);write(target/'batch-summary.json',batches)
        if name=='fault':
            by_rank={rank:dict(frames=[],complete=True,dropped=0) for rank in self.plan['members']}
            cursor=0
            while True:
                page=self.control_call(target,'frames-'+str(cursor),'frames',dict(cursor=cursor,limit=32))
                next_cursors=set()
                for row in page['ranks']:
                    value=row['value'];dest=by_rank[row['rank']]
                    dest['frames'].extend(value['frames']);dest['complete']&=value['complete'];dest['dropped']=value['dropped']
                    next_cursors.add(value['next_cursor'])
                if len(next_cursors)!=1:raise ValueError('B3_BATCH_RANK_FRAME_PAGINATION_MISMATCH')
                cursor=next_cursors.pop()
                if cursor is None:break
            write(target/'batch-frame-review.json',[joined_frames(by_rank,ids,self.plan['members']) for ids in request_sets])
        return results


if __name__=='__main__':Batch026Executor(sys.argv[1],sys.argv[2]).run()
