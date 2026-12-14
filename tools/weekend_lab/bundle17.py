"""Build reviewed adapter dependencies for a standalone offline increment."""
from v4_1214 import ROOT,D,OUT,sha,json,pack
I=OUT/'increment'
T=ROOT/'dcatpfi_tools'
def compile_cases(m):
    q='indexer' if m=='v41' else 'output'
    rules={
      'indexer':('AscendReplicatedLinear','int8',29,'AscendLinearMethod','compressed'),
      'output':('AscendRowParallelLinear','int8',29,'AscendLinearMethod','plain'),
      'shared':('AscendRowParallelLinear','int8',29,'AscendLinearMethod','nonhash'),
      'norm':('AscendRMSNorm','bfloat16',2,'NoneType','plain'),
      'mlp':('DeepseekV41MoE' if m=='v41' else 'DeepseekV4MoE',None,None,'NoneType','plain'),
      'head':('AscendParallelLMHead','bfloat16',2,'UnquantizedEmbeddingMethod','global'),
      'sampler':('random_sample','float32',None,'NoneType','global'),
      'group':('tp.all_reduce','bfloat16',None,'NoneType','global')}
    cases=[]
    def add(i,s,role,adapter='step',restore='detach',**extra):
        cls,dt,fmt,quant,layer=rules[role]
        rule=dict(component=role,cls=cls,dtype=dt,format=fmt,quant=quant,kind=layer)
        req=dict(prompt=list(range(30,94)),temperature=int(i==24),seed=42,max_tokens=1,ignore_eos=True,return_token_ids=True)
        cases.append(dict(row=i,variant=s,rule=rule,select='only' if layer=='global' else 'last' if role=='shared' else 'first',
            request=req,owners='vocab' if i==12 else 'all',adapter=adapter,restore=restore,**extra))
    for i,s in [(7,'mlp_contribution_loss'),(9,'quant_saturation'),(10,'scale_overestimate'),(11,'activation_requant'),(12,'vocabulary_collapse'),(18,'norm_output'),(19,'accumulation_precision'),(30,'norm_variance_under'),(31,'scale_transfer_corruption'),(37,'rounding_bias'),(38,'communication_quant.entry')]:
        add(i,'b3.row'+str(i)+'.'+s,{7:'mlp',12:'head',18:'norm',19:'head',30:'norm',38:'group'}.get(i,q),
            restore='vocab_bytes' if i==12 else 'detach',**({'tokens':[10,11,12]} if i==12 else {}))
    add(23,'b3.row23.nonfinite_projection','shared','projection')
    add(24,'b3.row24.sampling_noise_bias','sampler','more')
    add(21,'ds.row21.indexer_scale' if m=='v41' else 'b3.row21.weight_scale_corruption',q,'more','snapshot',regions=2)
    add(2,'ds.row2.indexer_requant' if m=='v41' else 'b3.row2.weight_requant',q,'more','snapshot',regions=1)
    return dict(model=m,schema=1,cases=cases)

def build():
    for m in ['v4','v41']:(I/(m+'.json')).write_bytes(pack(compile_cases(m)))
    for path in (T/'address_ranges.py',T/'position_products.py',T/'position_dynamic.py',T/'position_worker.py',D/'projection_probe.py',D/'more_probe.py'):
        s=path.read_text(encoding='utf8')
        if path.name=='position_worker.py':
            s=s[:s.index('class Experiment')].replace('from .discover_worker import Discovery,inspect_env','')
            s=s[:s.index('class WindowKV')]+s[s.index('class Step:'):]
            s=s[:s.index("        elif n.startswith('generic.kv.")]+s[s.index("        elif k=='@tp.all_reduce'"):]
            s=s.replace('            assert delta(old,w)==0',"""            assert delta(old,w)==0
            import hashlib
            digest=lambda a:hashlib.sha256(a.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            self.result['restored_bytes']=[digest(old),digest(w)]""")
        if path.name in ('projection_probe.py','more_probe.py'):
            # Called only by the checked session. No standalone extension registration.
            s=s.replace("os.environ.get('DCAT_POSITION_ADMIN')=='projection23'","self.authorized")
            s=s.replace("Path('/evidence/","Path(__file__).with_name('")
            s=s.replace("str(cfg.load_config.load_format)=='dummy' and ","")
            s=s.replace("r['tp']==r['ep']==[0,1]","r['tp']==r['ep']==list(range(self.world))")
            if path.name=='more_probe.py':
                i=s.index("                    suffix='.layers.")
                j=s.index('                    m=modules[site]',i)
                s=s[:i]+"""                    site=self.resolved
                    suffix=site
"""+s[j:]
            else:
                s=s.replace("assert idx==cfg.model_config.hf_text_config.num_hidden_layers-1","assert site==self.resolved and idx==cfg.model_config.hf_text_config.num_hidden_layers-1")
        s=s.replace('from .position_', 'from position_').replace('from .address_ranges','from address_ranges')
        compile(s,str(path),'exec')
        (I/path.name).write_bytes(s.encode())
    entries=sorted(f for f in I.iterdir() if f.is_file() and f.name!='SHA256SUMS')
    (I/'SHA256SUMS').write_bytes(''.join(sha(f.read_bytes())+'  '+f.name+'\n' for f in entries).encode())
if __name__=='__main__':build()
