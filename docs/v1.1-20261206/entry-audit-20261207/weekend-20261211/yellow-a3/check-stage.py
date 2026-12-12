"""Check the plain-server receipt, then ensure that the previous listener is gone."""
import hashlib,json,socket,sys
from pathlib import Path

def check(root):
    names={'health.raw','models.raw','request.json','inference.raw','after.raw'}
    hashes=json.loads((root/'hashes.json').read_bytes())
    if set(hashes)!=names or any(hashlib.sha256((root/k).read_bytes()).hexdigest()!=hashes[k] for k in names):
        raise ValueError('PLAIN_RECEIPT_MISSING_OR_CHANGED')
    data=json.loads((root/'inference.raw').read_bytes())
    if (not data['choices'][0]['text'] or data['usage']['completion_tokens']<=0 or
            json.loads((root/'request.json').read_bytes())['model']!='acceptance' or
            'acceptance' not in [m['id'] for m in json.loads((root/'models.raw').read_bytes())['data']]):
        raise ValueError('PLAIN_INFERENCE_UNPROVEN')
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',19350))
if __name__=='__main__':check(Path(sys.argv[1]))
