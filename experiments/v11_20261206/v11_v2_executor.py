"""Initial three V2 roles, with the actual model's single-user chat template."""
import hashlib,json,subprocess,sys
from pathlib import Path
from rc1_acceptance_executor import AcceptanceExecutor
from v11_injection_window import INITIAL

TOKENIZER_SHA='31181eaf79394ea26728d95ecb54fe7c8413e6f56085dbabc8b0818134380ec8'
def prompt(text):return '<｜begin▁of▁sentence｜>User: '+text+'\n\nAssistant:'


class V2Initial(AcceptanceExecutor):
    def __init__(self,root,plan):
        super().__init__(root,plan)
        if self.plan['mode']!='acceptance' or {i['internal_name'] for i in self.plan['items']}!=INITIAL:
            raise ValueError('V11_V2_INITIAL_THREE_ACCEPTANCE_ONLY')
        if self.plan.get('tokenizer_config_sha256')!=TOKENIZER_SHA:raise ValueError('V11_V2_TOKENIZER_PLAN')
        code='import pathlib,hashlib;print(hashlib.sha256(pathlib.Path("/model/tokenizer_config.json").read_bytes()).hexdigest())'
        r=subprocess.run(['docker','exec',self.container,'python','-c',code],capture_output=True,text=True,timeout=30)
        if r.returncode or r.stdout.strip()!=TOKENIZER_SHA:raise ValueError('V11_V2_TOKENIZER_BYTES_CHANGED')

    def format_prompt(self,text):return prompt(text)


if __name__=='__main__':V2Initial(sys.argv[1],sys.argv[2]).run()
