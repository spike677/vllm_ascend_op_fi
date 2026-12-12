"""Replay negative controls against a verified copy. No edits to originals."""
import json
from copy import deepcopy
from archive import BASE
from q4_qsa_trial import MODES, verify


def run():
    path=BASE/'dcat-blue-q4-1212-product-qsa-r1'
    cases=[]
    for mode in MODES:
        raw=json.loads((path/(mode+'-status.json')).read_bytes())
        verify(raw,mode)
        for field in (('ids','weights','output','first_topk','reader') if mode=='router' else ('selection',))+('request','reader_frame'):
            data=deepcopy(raw)
            del data['ranks'][1]['value']['state_events'][1][field]
            cases.append((mode,field,data))
        if mode=='router':
            for field,value in [('first_topk',[0]*8),('first_topk',list(range(7))+[256]),('reader','wrong')]:
                data=deepcopy(raw)
                data['ranks'][0]['value']['state_events'][0][field]=value
                cases.append((mode,field,data))
    for mode,field,data in cases:
        try:verify(data,mode)
        except (KeyError,AssertionError):continue
        raise AssertionError((mode,field))
    print(len(MODES),'originals accepted;',len(cases),'bad controls refused')


if __name__=='__main__':run()
