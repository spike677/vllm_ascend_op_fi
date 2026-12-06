"""Unmeasured daily throughput, separate from the full-logits recovery check.

Runs only after this candidate/item has a SHA-verified successful development
review. It never replaces that review or grants qualification.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
from server_executor import Executor,write
from queue_policy import target_counts_valid


class DailySpeed(Executor):
    def generate(self,path,label,prompt,tokens,temperature):
        rid=self.output.name+'-'+path.parent.name+'-'+path.name+'-'+label
        body=dict(model='acceptance',prompt=prompt,max_tokens=tokens,temperature=temperature,
                  seed=42,return_token_ids=True,request_id=rid)
        self.begin(label);start=time.monotonic()
        result,sha=self.post('/v1/completions',body,timeout=max(5*self.timing.request_seconds,300)+20)
        seconds=time.monotonic()-start;self.end()
        write(path/(label+'.json'),dict(request=body,response=result,response_sha256=sha,seconds=seconds))
        count=result.get('usage',{}).get('completion_tokens')
        return dict(choices=result.get('choices',[]),nonfinite=result.get('status')=='NONFINITE_RESULT',
                    seconds=seconds,completion_tokens=count,tokens_per_second=count/seconds if count and seconds>0 else None)

    def run_item(self,item):
        proof=(self.root/item['prior_review']).resolve();proof.relative_to(self.root)
        assert hashlib.sha256(proof.read_bytes()).hexdigest()==item['prior_sha256']
        review=json.loads(proof.read_bytes())
        assert review['status']=='PASSED' and review['source_manifest_sha256']==self.plan['source_manifest_sha256']
        path=self.output/item['name'].replace('.','_');path.mkdir()
        self.state.update(item=item['name'],active=False);self.save()
        self.control_call(path,'measurement-off','measurement',dict(enabled=False))
        baseline=self.stage(path,'baseline',item)
        if any(r['nonfinite'] for r in baseline):raise ValueError('DAILY_SPEED_BASELINE_NONFINITE')
        self.state['active']=None;self.save()
        try:
            self.cli(path,'inject','inject',item['name']);self.state['active']=True;self.save()
            fault=self.stage(path,'fault',item)
            status=self.cli(path,'query','query',item['name'])
        finally:
            if self.state['active'] is True and not self.hung:
                self.cli(path,'clean','clean',item['name']);self.state['active']=False;self.save()
        restored=self.stage(path,'restored',item)
        audit=self.control_call(path,'audit','audit')
        clean=[dict(rank=r['rank'],clean=r['ok'] and r['value']['owner'] is None and
                    all(r['value'][k]==0 for k in ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions')),
                    recovery_required=r['value']['recovery_required']) for r in audit['ranks']]
        exact=all(a['choices']==b['choices'] and not b['nonfinite'] for a,b in zip(baseline,restored))
        proof_counts=(sorted(r['rank'] for r in status['ranks'])==sorted(self.plan['members']) and
                      all(r['ok'] and target_counts_valid(r['value']) for r in status['ranks']))
        audit_ok=(sorted(r['rank'] for r in clean)==sorted(self.plan['members']) and
                  all(r['clean'] and not r['recovery_required'] for r in clean))
        def totals(rows):
            seconds=sum(r['seconds'] for r in rows)
            tokens=sum(r['completion_tokens'] or 0 for r in rows)
            known=all(r['completion_tokens'] is not None for r in rows)
            return dict(seconds=seconds,tokens=tokens,tokens_per_second=tokens/seconds if known else None,
                        all_responses_have_token_usage=known,
                        nonfinite_requests=sum(r['nonfinite'] for r in rows))
        write(path/'review.json',dict(status='PASSED' if exact and proof_counts and audit_ok else 'FAILED',
            measurement_enabled=False,mode='daily',qualification_granted=False,
            prior_full_logits_review=dict(path=str(proof),sha256=item['prior_sha256']),
            source_manifest_sha256=self.plan['source_manifest_sha256'],
            baseline=totals(baseline),fault=totals(fault),restored=totals(restored),
            answer_recovery_exact=exact,audit=clean))
        if not exact or not proof_counts or not audit_ok:raise ValueError('DAILY_SPEED_REVIEW_FAILED')
        self.ledger.complete(item['name'],[p for p in path.rglob('*') if p.is_file()],clean)
        self.state.setdefault('completed',[]).append(item['name']);self.save()


if __name__=='__main__':DailySpeed(sys.argv[1],sys.argv[2]).run()
