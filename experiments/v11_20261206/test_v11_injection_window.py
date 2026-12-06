import copy,pathlib,unittest
from v11_injection_window import compare,validate_root,validate_launch,select,INITIAL,SOURCE,IMAGE,MODELS
from survey_result_review import digest

class InjectionWindowTests(unittest.TestCase):
    def fixtures(self):
        names=sorted(INITIAL)+['n'+str(i) for i in range(64)];survey=[];boot=[]
        for rank in (0,1):
            recipes={n:dict(supported=True,recipe=dict(name=n,gain=8),recipe_sha256='a'*64,targets=[dict(name='layer.1',source_sha256='b'*64)]) for n in names}
            row=dict(rank=rank,members=[0,1],readonly_verified=True,permit_installed=False,fault_binding_installed=False,qualified=False,
                     recipes={n:dict(catalogue=copy.deepcopy(v)) for n,v in recipes.items()},
                     c22_target_comparison=dict(status='MATCHED',internal_recipes=67,recipes={n:dict(matched=True,same_live_objects=True) for n in names}))
            row['sha256']=digest(row);survey.append(row)
            boot.append(dict(rank=rank,ok=True,value=dict(recipes=recipes)))
        return dict(exit_code=0,mode='daily',ranks=boot),dict(status='READONLY_COMPLETE',qualified=False,ranks=survey),names

    def test_targets_parameters_and_rank_are_checked(self):
        b,s,n=self.fixtures();self.assertEqual(compare(b,s,n,'qwen')['status'],'SURVEY_BOOTSTRAP_MATCHED')
        for alteration in ('target','parameter','rank','source'):
            b,s,n=self.fixtures()
            if alteration=='target':b['ranks'][1]['value']['recipes'][n[0]]['targets'][0]['name']='layer.2'
            elif alteration=='parameter':b['ranks'][1]['value']['recipes'][n[0]]['recipe']['gain']=4
            elif alteration=='source':b['ranks'][1]['value']['recipes'][n[0]]['targets'][0]['source_sha256']='c'*64
            else:b['ranks'].pop()
            with self.assertRaises(ValueError):compare(b,s,n,'qwen')

    def test_v2_cannot_expand_beyond_three_roles(self):
        b,s,n=self.fixtures();b['mode']='acceptance';self.assertEqual(compare(b,s,sorted(INITIAL),'v2')['profile'],'v2')
        with self.assertRaisesRegex(ValueError,'V2_SCOPE'):compare(b,s,n,'v2')
        b['ranks'][0]['value']['recipes'][n[0]]['supported']=False
        with self.assertRaisesRegex(ValueError,'NOT_SUPPORTED'):compare(b,s,sorted(INITIAL),'v2')

    def test_root_candidate_and_mode_are_explicit(self):
        config=dict(container='dcat-v11-regression-q01',mode='daily',executor='rc1_daily_executor.py',profile='qwen',source_manifest_sha256=SOURCE,candidate_name='v11-a04')
        validate_root(pathlib.Path('v11-a2-20261206/q01'),config)
        self.assertEqual(select(pathlib.Path('/task'),config),pathlib.Path('/task/v11-candidates/a04'))
        for key,value in (('mode','acceptance'),('candidate_name','../../other'),('source_manifest_sha256','a'*64)):
            changed=dict(config);changed[key]=value
            with self.assertRaises(ValueError):
                validate_root(pathlib.Path('v11-a2-20261206/q01'),changed);select(pathlib.Path('/task'),changed)

    def test_model_is_readonly_and_only_cards_two_five(self):
        config=dict(profile='qwen',mode='daily');args=['docker','run','--device','/dev/davinci2','--device','/dev/davinci5','-v',MODELS['qwen']+':/model:ro','-v','/candidate:/candidate:ro',IMAGE]
        script='export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so\npython -m dcatpfi_tools.b3_serve --worker-extension-cls module.b3_extension.B3Extension --tensor-parallel-size 2'
        self.assertEqual(validate_launch(config,args,script)['status'],'PASSED')
        for a,s in (([v.replace('/model:ro','/model:rw') for v in args],script),([v.replace('davinci5','davinci6') for v in args],script),(args,script+' --enable-expert-parallel')):
            with self.assertRaises(ValueError):validate_launch(config,a,s)


if __name__=='__main__':unittest.main()
