"""Export reviewed checkpoint files without changing the live campaign."""
import base64
import hashlib
import json
from pathlib import Path
import sys


def export(root):
    root=Path(root).resolve()
    from review_campaign import summarize
    review=summarize(root)
    state=json.loads((root/'campaign-state.json').read_bytes())
    files={}
    def add(path):
        path=path.resolve()
        relative=path.relative_to(root).as_posix()
        raw=path.read_bytes()
        files[relative]=dict(sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode())
    for row in state['items']:
        if row['public_name'] not in review['screenshot_ready']:continue
        for phase,record in row['phases'].items():
            path=Path(record['review']).parent
            if phase=='daily':
                for p in path.rglob('*.json'):add(p)
            else:
                for name in ('review.json','query.json','clean.json','fault/batch-frame-review.json',
                             'baseline/summary.json','fault/summary.json','restored/summary.json','uninjected-stability/review.json'):
                    if (path/name).exists():add(path/name)
                for p in path.glob('*/*-request-join.json'):add(p)
                for p in path.glob('fault/frames-*.json'):add(p)
    return dict(review=review,files=files)


if __name__=='__main__':print(json.dumps(export(sys.argv[1])))
