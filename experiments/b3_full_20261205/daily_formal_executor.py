"""Fresh daily CFE checks with observation disabled; no historical pass import."""
import sys
from daily_speed import DailySpeed
from daily_formal_review import review
from server_executor import write


class DailyFormal(DailySpeed):
    def run_item(self,item):
        if self.mode!='daily':raise ValueError('DAILY_STARTUP_REQUIRED')
        path=self.output/item['name'].replace('.','_');path.mkdir()
        self.state.update(item=item['name'],active=False);self.save()
        self.control_call(path,'measurement-off','measurement',dict(enabled=False))
        self.cli(path,'list','list','')
        self.cli(path,'show','show',item['name'])
        baseline=self.stage(path,'baseline',item)
        repeated=self.stage(path,'baseline-repeat',item)
        if any(a['nonfinite'] or b['nonfinite'] or a['choices']!=b['choices']
               for a,b in zip(baseline,repeated)):
            raise ValueError('DAILY_UNINJECTED_BASELINE_UNSTABLE')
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
        result=review(baseline,repeated,fault,restored,status,audit,self.plan['members'])
        def totals(rows):
            seconds=sum(r['seconds'] for r in rows)
            known=all(r.get('completion_tokens') is not None for r in rows)
            tokens=sum(r.get('completion_tokens') or 0 for r in rows)
            return dict(seconds=seconds,tokens=tokens,tokens_per_second=tokens/seconds if known and seconds>0 else None,
                        all_responses_have_token_usage=known)
        result.update(mode='daily',source_manifest_sha256=self.plan['source_manifest_sha256'],
                      baseline=totals(baseline),fault=totals(fault),restored=totals(restored))
        write(path/'review.json',result)
        if result['status']!='PASSED':raise ValueError('DAILY_FORMAL_REVIEW_FAILED')
        self.ledger.complete(item['name'],[p for p in path.rglob('*') if p.is_file()],result['audit'])
        self.state.setdefault('completed',[]).append(item['name']);self.save()


if __name__=='__main__':DailyFormal(sys.argv[1],sys.argv[2]).run()
