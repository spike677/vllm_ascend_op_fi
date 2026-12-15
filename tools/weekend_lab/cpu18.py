"""Record local CPU checks, exact file identities and test names. Never infers NPU coverage."""
import hashlib
from pathlib import Path
import platform
import sys
import unittest
from v4_1214 import OUT as O,pack,sha,D
from release18 import USAGE,F
import torch

class Report(unittest.TextTestResult):
    def startTestRun(self):self.cases=[]
    def addSuccess(self,test):
        self.cases.append(test.id())
        super().addSuccess(test)

def hashes(root,names):
    return {n:sha((root/n).read_bytes()) for n in names}

def main():
    suite=unittest.TestSuite(unittest.defaultTestLoader.discover(str(D),pattern=p)
                      for p in ('test_*17.py','test_*18.py'))
    result=unittest.TextTestRunner(resultclass=Report).run(suite)
    if not result.wasSuccessful() or result.skipped or len(result.cases)!=result.testsRun:
        raise SystemExit(1)
    names={name.split('.')[0]+'.py' for name in result.cases}
    names.update(('sitefacts18.py','routes18.py','import18.py','pack18.py','ds_trace18.py','ds_base_trace18.py','target_check18.py','cpu18.py'))
    data=dict(files=hashes(D,sorted(names)),host=hashes(F,USAGE),count=result.testsRun,
              passed=result.wasSuccessful(),test_ids=sorted(result.cases),errors=len(result.errors),
              failures=len(result.failures),python=platform.python_version(),torch=str(torch.__version__),
              backend='CPU',devices_used=False,qualification_granted=False)
    (O/'review18'/'cpu18.json').write_bytes(pack(data))
    print('PASSED',result.testsRun,sha(pack(data)))
if __name__=='__main__':main()
