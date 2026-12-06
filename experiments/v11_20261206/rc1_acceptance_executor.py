"""Frozen c22 acceptance collection; bounded trace cycles, full request suite.

This is a test tool outside the installed product. A cycle with no text change
is retained, not discarded. Qualification requires effects over the full suite,
every recovery, every rank, installed identity and separate negative review.
"""
import json
from pathlib import Path
import sys
import time
if __name__=='__main__':sys.path.insert(0,str(Path(sys.argv[1])/'tools-r3'))
from server_executor import Executor,write
from queue_policy import target_counts_valid
from acceptance_extract import extract


from rc1_acceptance_review import suite_review,audit_zero


class AcceptanceExecutor(Executor):
    def cycle_questions(self,questions):
        return [[question] for question in questions]

    def run_item(self,item):
        if self.mode!='acceptance':raise ValueError('ACCEPTANCE_STARTUP_REQUIRED')
        name=item['name'];path=self.output/name.replace('.','_');path.mkdir(exist_ok=True)
        self.state.update(item=name,active=False);self.save()
        boot=self.control_call(path,'acceptance-startup','bootstrap')
        if boot.get('mode')!='acceptance':raise ValueError('ACCEPTANCE_STARTUP_REQUIRED')
        shown=self.cli(path,'show','show',name)
        expected={r['rank']:set(t['name'] for t in r['value']['targets']) for r in shown['ranks']}
        if sorted(expected)!=sorted(self.plan['members']):raise ValueError('SHOW_RANK_SET')
        warm=path/'uninjected-stability';warm.mkdir()
        prompt=self.format_prompt(item.get('prefix','')+self.plan['questions'][0])
        priming=self.generate(warm,'cold',prompt,4,item.get('temperature',0))
        stable=[self.generate(warm,'repeat'+str(i),prompt,4,item.get('temperature',0)) for i in range(2)]
        write(warm/'review.json',dict(cold=priming,repeats=stable,no_injection=True))
        if any(r['nonfinite'] for r in [priming,*stable]):raise ValueError('WARMUP_NONFINITE')
        if stable[0]['hashes']!=stable[1]['hashes'] or stable[0]['choices']!=stable[1]['choices']:
            raise ValueError('UNINJECTED_BASELINE_UNSTABLE')
        questions=list(self.plan['questions']);units=[]
        # One original question (4 then 8 tokens) per owner. This retains all
        # sixteen requests without exceeding c22's fixed 8192-event capacity.
        # B8 uses its separate batch adapter and is not split into B1 requests.
        if len(questions)!=8:raise ValueError('FULL_EIGHT_QUESTION_SUITE_REQUIRED')
        groups=self.cycle_questions(questions)
        for index,group_questions in enumerate(groups):
            boundary=json.loads((self.root/'window-state.json').read_bytes())
            if time.time()>=boundary['stop_new_work_epoch']:raise ValueError('WINDOW_SAFE_BOUNDARY_REACHED')
            unit=path/(name.replace('.','_')+'-q'+str(index));unit.mkdir()
            self.plan['questions']=group_questions
            self.state.update(item=name,question=index,active=False);self.save()
            baseline=self.stage(unit,'baseline',item)
            if any(x['nonfinite'] for x in baseline):raise ValueError('BASELINE_NONFINITE')
            self.state['active']=None;self.save()
            try:
                enabled=self.cli(unit,'inject','inject',name);self.state['active']=True;self.save()
                owners={r['value']['owner'] for r in enabled['ranks']}
                if len(owners)!=1:raise ValueError('OWNER_RANK_MISMATCH')
                # Same formal CFE command must reject and leave the active
                # binding in place. The following fault requests prove liveness.
                duplicate=False
                try:self.cli(unit,'duplicate-inject','inject',name)
                except RuntimeError:
                    self.state['active']=True;self.save() # original owner remains active
                    reply=json.loads((unit/'duplicate-inject.json').read_bytes())
                    response=reply['response']
                    duplicate=(reply['returncode']==response.get('exit_code')==4 and
                               response.get('state_unchanged') is True and response.get('service_healthy') is True)
                if not duplicate:raise ValueError('DUPLICATE_INJECT_NEGATIVE_FAILED')
                fault=self.stage(unit,'fault',item)
                status=self.cli(unit,'query','query',name)
            finally:
                if self.state['active'] is True and not self.hung:
                    self.cli(unit,'clean','clean',name);self.state['active']=False;self.save()
            trace=unit/'acceptance-trace';trace.mkdir()
            result=extract(enabled,members=self.plan['members'],
                rpc=lambda action,payload:self.control_call(trace,'page-'+str(len(list(trace.glob('raw-*.json')))),action,payload),
                save=lambda i,payload,response:write(trace/('raw-'+str(i)+'.json'),dict(payload=payload,response=response)))
            write(trace/'review.json',{k:v for k,v in result.items() if k!='pages'})
            coverage={}
            for rank,proof in result['review']['ranks'].items():
                sites=proof['sites']
                coverage[rank]=all(any(s==target or s.startswith(target+'/') for s in sites) for target in expected[rank])
            if not all(coverage.values()):raise ValueError('TRACE_TARGET_COVERAGE_INCOMPLETE')
            restored=self.stage(unit,'restored',item)
            audit=self.control_call(unit,'audit','audit')
            checks=[dict(restored=a['choices']==b['choices'] and a['hashes']==b['hashes'],
                         answer_changed=not f['nonfinite'] and [c.get('text') for c in a['choices']]!=[c.get('text') for c in f['choices']],
                         nonfinite=f['nonfinite']) for a,f,b in zip(baseline,fault,restored)]
            counts=[dict(rank=r['rank'],passed=r.get('ok') is True and target_counts_valid(r['value'])
                         and set(t['name'] for t in r['value']['targets'])==expected[r['rank']],
                         eight_counts=result['review']['ranks'][r['rank']]['counts'],
                         targets=r['value']['targets']) for r in status['ranks']]
            u=dict(question=index,owner=next(iter(owners)),checks=checks,counts=counts,
                   trace_status=result['review']['status'],audit_zero=audit_zero(audit,self.plan['members']),
                   duplicate_inject_refused=duplicate,site_coverage=coverage,qualified=False)
            write(unit/'cycle-review.json',u);units.append(u);write(path/'cycles.json',units)
            if not u['audit_zero'] or not all(c['restored'] for c in checks) or not all(c['passed'] for c in counts):
                raise ValueError('ACCEPTANCE_CYCLE_FAILED')
        self.plan['questions']=questions
        result=suite_review(units,len(groups),self.plan['members'])
        result.update(source_manifest_sha256=self.plan['source_manifest_sha256'],mode=self.mode)
        write(path/'review.json',result)
        if result['status']!='EVIDENCE_COLLECTED':raise ValueError('ACCEPTANCE_SUITE_FAILED')
        self.ledger.complete(name,[p for p in path.rglob('*') if p.is_file()],
                             [dict(rank=r,clean=True,recovery_required=False) for r in self.plan['members']])
        self.state.setdefault('completed',[]).append(name);self.save()


if __name__=='__main__':AcceptanceExecutor(sys.argv[1],sys.argv[2]).run()
