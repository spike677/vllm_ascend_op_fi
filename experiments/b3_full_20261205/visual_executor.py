"""Use real chat/image ingress with the fixed queue and standard cleanup."""
import sys
import time
from server_executor import Executor,write
from visual_request import fixture,body,result
from profile_preflight import check


class VisualExecutor(Executor):
    def __init__(self,root,plan):
        super().__init__(root,plan)
        if self.plan.get('profile')!='vision':raise ValueError('B3_VISUAL_PROFILE_REQUIRED')
        image=self.plan['image']
        self.image=fixture(image['path'],image['sha256'])
        for item in self.plan['items']:
            if '.visual_' not in item['name'] and '.spatial_padding' not in item['name']:
                raise ValueError('B3_VISUAL_RECIPE_REQUIRED')
            check(item,'vision',image=image['path'],image_sha256=image['sha256'])
        write(self.output/'image-identity.json',{k:v for k,v in self.image.items() if k!='url'})

    def format_prompt(self,text):return text

    def generate(self,path,label,prompt,tokens,temperature):
        if temperature!=0:raise ValueError('B3_VISUAL_FIXED_TEMPERATURE')
        self.control_call(path,label+'-observe','measurement',dict(enabled=True))
        rid=self.output.name+'-'+path.parent.name+'-'+path.name+'-'+label
        request=body(self.image,prompt,tokens,rid)
        write(path/(label+'.request.json'),request)
        self.begin(label);start=time.monotonic()
        response,sha=self.post('/v1/chat/completions',request,timeout=max(5*self.timing.request_seconds,300)+20)
        seconds=time.monotonic()-start
        write(path/(label+'.json'),dict(request=request,response=response,response_sha256=sha,seconds=seconds))
        self.end()
        evidence=self.control_call(path,label+'-evidence','evidence',dict(request_id='chatcmpl-'+rid))
        return result(response,evidence,self.plan['members'],rid,seconds,self.image['sha256'])


if __name__=='__main__':VisualExecutor(sys.argv[1],sys.argv[2]).run()
