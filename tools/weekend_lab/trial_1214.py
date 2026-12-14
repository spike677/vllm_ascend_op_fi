from micro_1214 import prepare,launch,sys
RUN="""def run():
    from control import run as trial,TP,LOGITS
    def generate(key):
        req=dict(prompt=[30+i%170 for i in range(64)],model='micro41',max_tokens=4,seed=42,temperature=0,
                 return_token_ids=True,ignore_eos=True)
        res=call('/v1/completions',req,600)
        save(key,res)
        assert res['usage']['completion_tokens']==4 and res['usage']['prompt_tokens']==64
        ids=res['choices'][0]['token_ids']
        assert len(ids)==4
        return ids
    for mode in (LOGITS,TP):
        save('state',dict(phase=mode))
        trial(call,save,generate,'MODEL',2,2,mode)
"""
if __name__=='__main__':launch(*prepare(sys.argv[1],sys.argv[2],RUN.replace('MODEL',sys.argv[1])))
