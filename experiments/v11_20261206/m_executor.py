"""Fixed M2 representatives: real registry inject, verified request, business, clean."""
import hashlib,json,pathlib,subprocess,sys,time,urllib.request
if __name__=='__main__':sys.path.insert(0,str(pathlib.Path(sys.argv[1])/'tools-r3'))
from server_executor import Executor,write
from queue_policy import target_counts_valid
from rc1_acceptance_review import audit_zero

from m_inject_review import review_inject, review_baseline, registry_arguments, review_catalogue

class MExecutor(Executor):
    def cli(self,path,label,verb,name):
        self.begin(label,{'inject':'enable','clean':'clean','query':'status','show':'inspect','list':'list'}[verb])
        started=time.monotonic()
        # Registry is the unchanged product endpoint; no claim about Yellow ELF placeholder semantics.
        command=['docker','exec','-e','DCAT_B3_OPERATIONS=/evidence/cli-operations',self.container,
                 'dcatpfi-b3-registry']+registry_arguments(verb,name)
        completed=subprocess.run(command,capture_output=True,text=True,timeout=600)
        (path/(label+'.stdout')).write_text(completed.stdout);(path/(label+'.stderr')).write_text(completed.stderr)
        write(path/(label+'-process.json'),dict(command=command,returncode=completed.returncode,seconds=time.monotonic()-started))
        matches=[s[10:] for s in completed.stdout.splitlines() if s.startswith('JSON_FILE=')]
        if len(matches)!=1:
            audit=self.control_call(path,label+'-receipt-failure-audit','audit')
            if audit_zero(audit,self.plan['members']):
                self.state['active']=False;self.save()
            raise ValueError('M_CLI_RECEIPT_MISSING')
        receipt=(self.root/pathlib.Path(matches[0]).relative_to('/evidence')).resolve();receipt.relative_to(self.root)
        result=json.loads(receipt.read_bytes())
        write(path/(label+'.json'),dict(response=result,returncode=completed.returncode,seconds=time.monotonic()-started,
            original=str(receipt),sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),command=command))
        self.end()
        if completed.returncode!=result['exit_code']:raise ValueError('M_CLI_EXIT_MISMATCH')
        if verb!='inject' and completed.returncode!=0:raise ValueError('M_CLI_REJECTED:'+str(result.get('code')))
        return result

    def run_item(self,item):
        name=item['name'];path=self.output/name.replace('.','_');path.mkdir()
        self.state.update(item=name,active=False);self.save()
        if not (self.output/'list.json').exists():
            catalogue=self.cli(self.output,'list','list',None)
            write(self.output/'list-review.json',review_catalogue(catalogue,(self.output/'list.stdout').read_text()))
        self.cli(path,'show','show',name)
        before=self.control_call(path,'before-audit','audit')
        if not audit_zero(before,self.plan['members']):raise ValueError('M_INITIAL_AUDIT_NOT_ZERO')
        prompt=self.format_prompt('Reply with the number 17 and nothing else.')
        warm=self.generate(path,'warmup',prompt,4,0)
        baseline=self.generate(path,'baseline',prompt,4,0)
        repeated=self.generate(path,'baseline-repeat',prompt,4,0)
        stability=review_baseline(warm,baseline,repeated)
        write(path/'baseline-review.json',stability)
        self.state['active']=None;self.save()
        enabled=self.cli(path,'inject','inject',name)
        self.state['active']=enabled['exit_code']==0
        if enabled.get('recovery_required'):self.state['active']=None
        self.save();review_inject(enabled,item['negative'])
        fault=None;status=None
        if not item['negative']:
            fault=self.generate(path,'fault-business',prompt,4,0)
            status=self.cli(path,'query','query',name)
            if not all(r['ok'] and target_counts_valid(r['value']) for r in status['ranks']):
                raise ValueError('M_BUSINESS_COUNTS_FAILED')
            self.cli(path,'clean','clean',name);self.state['active']=False;self.save()
        restored=self.generate(path,'restored-business',prompt,4,0)
        if baseline['hashes']!=restored['hashes'] or baseline['choices']!=restored['choices']:
            raise ValueError('M_FULL_BUSINESS_OUTPUT_NOT_RESTORED')
        audit=self.control_call(path,'audit','audit')
        if not audit_zero(audit,self.plan['members']):raise ValueError('M_FINAL_AUDIT_NOT_ZERO')
        with urllib.request.urlopen(self.url+'/b3/readiness',timeout=10) as response:ready=json.load(response)
        if not ready['ready'] or ready['recovery_required']:raise ValueError('M_SERVICE_NOT_READY')
        write(path/'review.json',dict(status='PASSED',name=name,negative=item['negative'],inject_code=enabled['exit_code'],
            verification=enabled['verification'],business_restored=True,readiness=ready,
            source_manifest_sha256=self.plan['source_manifest_sha256'],qualification_granted=False))
        audits=[dict(rank=r['rank'],clean=True,recovery_required=False) for r in audit['ranks']]
        self.ledger.complete(name,[p for p in path.rglob('*') if p.is_file()],audits)
        self.state.setdefault('completed',[]).append(name);self.save()

if __name__=='__main__':MExecutor(sys.argv[1],sys.argv[2]).run()
