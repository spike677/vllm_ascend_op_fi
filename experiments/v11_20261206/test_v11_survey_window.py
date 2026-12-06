import copy,unittest
from v11_survey_window import validate,SOURCE,IMAGE,EXTENSION,MODELS


class SurveyWindowTests(unittest.TestCase):
    def fixture(self):
        config=dict(profile='qwen',source_manifest_sha256=SOURCE,container='dcat-v11-survey-s01',port=18963)
        args=['docker','run','--name',config['container'],'--device=/dev/davinci2','--device=/dev/davinci5',
              '-v',MODELS['qwen']+':/model:ro','-v','/candidate/a04:/candidate:ro',IMAGE]
        script='export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so\nexport DCAT_B3_HCCL_LIBRARY=/candidate/native/libb3_hccl_quant.so\nexport DCAT_B3_HCCL_SHA256=379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17\npython /evidence/tools/v11_survey_server.py --host 127.0.0.1 --port 18963 --tensor-parallel-size 2 --worker-extension-cls '+EXTENSION
        return config,args,script

    def test_readonly_qwen_and_v2_are_explicit(self):
        for model in ('qwen','v2'):
            config,args,script=self.fixture();config['profile']=model
            args=[v.replace(MODELS['qwen'],MODELS[model]) for v in args]
            self.assertFalse(validate(config,args,script)['injection_server'])

    def test_wrong_identity_cards_or_injection_entry_rejected(self):
        for fault in ('source','model_write','extra_card','wrong_card','preload','missing_preload','server','ep','public','port','model_twice'):
            c,a,s=self.fixture()
            if fault=='source':c['source_manifest_sha256']='0'*64
            elif fault=='model_write':a=[v.replace(':/model:ro',':/model:rw') for v in a]
            elif fault=='extra_card':a+=['--device','/dev/davinci6']
            elif fault=='wrong_card':a=[v.replace('/dev/davinci5','/dev/davinci4') for v in a]
            elif fault=='preload':s='export LD_PRELOAD=/x\n'+s
            elif fault=='missing_preload':s=s.replace('export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so\n','')
            elif fault=='server':s+=' b3_serve'
            elif fault=='ep':s+=' --enable-expert-parallel'
            elif fault=='public':s=s.replace('127.0.0.1','0.0.0.0')
            elif fault=='port':c['port']=18962
            else:a+=['-v',MODELS['qwen']+':/model:ro']
            with self.subTest(fault=fault),self.assertRaises(ValueError):validate(c,a,s)


if __name__=='__main__':unittest.main()
