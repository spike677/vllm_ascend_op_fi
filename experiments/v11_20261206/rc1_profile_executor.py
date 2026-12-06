"""Acceptance adapters: real image requests, same-batch B8, and real >4096 inputs."""
import hashlib,json,sys,urllib.request,subprocess
from pathlib import Path
if __name__=='__main__':sys.path.insert(0,str(Path(sys.argv[1])/'tools-r3'))
from rc1_acceptance_executor import AcceptanceExecutor
from server_executor import write
from visual_executor import VisualExecutor
from visual_request import fixture
from batch_v026 import Batch026Executor


class AcceptanceVision(AcceptanceExecutor):
    def __init__(self,root,plan):
        super().__init__(root,plan)
        if self.plan['profile'] not in ('vision','unified'):raise ValueError('VISION_PROFILE_REQUIRED')
        self.image=fixture(self.plan['image']['path'],self.plan['image']['sha256'])
        write(self.output/'image-identity.json',{k:v for k,v in self.image.items() if k!='url'})

    def format_prompt(self,text):return text
    generate=VisualExecutor.generate

    def post(self,path,request,timeout=300):
        if path=='/v1/chat/completions':
            self.begin('reset-encoder-cache','reset_encoder_cache')
            req=urllib.request.Request(self.url+'/reset_encoder_cache',data=b'{}',headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=30) as response:
                raw=response.read();status=response.status
            self.end()
            if status!=200:raise ValueError('ENCODER_CACHE_RESET_FAILED')
            with (self.output/'encoder-cache-resets.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(request_id=request['request_id'],status=status,sha256=hashlib.sha256(raw).hexdigest()))+'\n')
            request['chat_template_kwargs']={'enable_thinking':False}
            self.begin('visual-request')
        return super().post(path,request,timeout)


class AcceptanceBatch(AcceptanceExecutor,Batch026Executor):
    def cycle_questions(self,questions):
        if len(questions)!=8:raise ValueError('B8_EIGHT_QUESTIONS_REQUIRED')
        # Each owner receives the entire eight-prompt batch at 4 and 8 tokens.
        return [list(questions),list(questions)]

    stage=Batch026Executor.stage


class AcceptanceLong(AcceptanceExecutor):
    def generate(self,path,label,prompt,tokens,temperature):
        result=super().generate(path,label,prompt,tokens,temperature)
        from rc1_long_request import usage
        usage(json.loads((path/(label+'.json')).read_bytes()))
        return result

    def validate_profile_trace(self,unit,trace):
        from rc1_long_request import check_cycle
        write(unit/'long-request-review.json',check_cycle(unit,trace,self.plan['members']))


class AcceptanceMixed(AcceptanceVision):
    """One full-capacity instance, explicit per-item request profile."""
    def __init__(self,root,plan):
        super().__init__(root,plan);self.profile=None
        from batch_request_ids import INPUT_PROCESSOR_PATH,INPUT_PROCESSOR_SHA256
        for path,expected in ((self.plan['completion_source_path'],self.plan['completion_source_sha256']),
                              (INPUT_PROCESSOR_PATH,INPUT_PROCESSOR_SHA256)):
            code='import pathlib,hashlib;print(hashlib.sha256(pathlib.Path('+repr(path)+').read_bytes()).hexdigest())'
            value=subprocess.run(['docker','exec',self.container,'python','-c',code],capture_output=True,text=True,timeout=30)
            if value.returncode or value.stdout.strip()!=expected:raise ValueError('PROFILE_REQUEST_ID_SOURCE_CHANGED')

    def run_item(self,item):
        self.profile=item['profile']
        if self.profile not in ('text','vision','b8','8k','communication'):raise ValueError('UNREVIEWED_PROFILE')
        original=self.plan['questions'];self.plan['questions']=list(item['questions'])
        try:return super().run_item(item)
        finally:self.plan['questions']=original

    def cycle_questions(self,questions):
        return AcceptanceBatch.cycle_questions(self,questions) if self.profile=='b8' else super().cycle_questions(questions)

    def format_prompt(self,text):
        from server_executor import Executor
        return text if self.profile=='vision' else Executor.format_prompt(self,text)

    def generate(self,path,label,prompt,tokens,temperature):
        from server_executor import Executor
        result=(VisualExecutor.generate if self.profile=='vision' else Executor.generate)(self,path,label,prompt,tokens,temperature)
        if self.profile=='8k':
            from rc1_long_request import usage
            usage(json.loads((path/(label+'.json')).read_bytes()))
        return result

    def validate_profile_trace(self,unit,trace):
        if self.profile=='8k':AcceptanceLong.validate_profile_trace(self,unit,trace)

    def stage(self,path,name,item):
        from server_executor import Executor
        return (Batch026Executor.stage if self.profile=='b8' else Executor.stage)(self,path,name,item)


def main(root,plan_path):
    plan=json.loads(Path(plan_path).read_bytes())
    cls={'vision':AcceptanceVision,'b8':AcceptanceBatch,'8k':AcceptanceLong,'unified':AcceptanceMixed}.get(plan.get('profile'),AcceptanceExecutor)
    cls(root,plan_path).run()


if __name__=='__main__':main(sys.argv[1],sys.argv[2])
