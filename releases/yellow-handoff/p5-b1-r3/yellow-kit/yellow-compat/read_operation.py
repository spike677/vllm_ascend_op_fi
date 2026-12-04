"""Read one r3 dcat stdout file and emit its saved JSON for existing T1--T7 checks."""
import argparse,hashlib,json
from pathlib import Path
from dcatpfi_tools.presentation import read_saved_output

def main():
 p=argparse.ArgumentParser();p.add_argument('stdout',type=Path);p.add_argument('--expected-exit',type=int,default=0);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 result=read_saved_output(a.stdout.read_text(encoding='utf8'))
 if result.get('exit_code',0)!=a.expected_exit:raise ValueError('OPERATION_EXIT_MISMATCH')
 raw=(json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode()
 with a.output.open('xb') as f:f.write(raw)
 print(json.dumps(dict(path=str(a.output.resolve()),sha256=hashlib.sha256(raw).hexdigest())))
if __name__=='__main__':main()
