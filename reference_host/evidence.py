"""Separate evidence pagination/export; never a dcat control response."""
import argparse,json
from dcatpfi_reference_host.evidence import page,export_archive,rotate

def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('page');p.add_argument('session');p.add_argument('--rank',type=int,required=True);p.add_argument('--segment',type=int,default=0);p.add_argument('--offset',type=int,default=0);p.add_argument('--max-bytes',type=int,default=49152)
    p=sub.add_parser('export');p.add_argument('session');p.add_argument('destination')
    p=sub.add_parser('rotate');p.add_argument('root');p.add_argument('--keep-sessions',type=int,default=20);p.add_argument('--max-bytes',type=int,default=5*1024**3)
    a=parser.parse_args();values=vars(a);action=values.pop('action')
    print(json.dumps({'page':page,'export':export_archive,'rotate':rotate}[action](**values)))
if __name__=='__main__':main()
