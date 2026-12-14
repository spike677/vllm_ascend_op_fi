"""Historic manual scope retired. yellow-kit-v4-r2 stays immutable.

Do not include manually selected cases in any prediction statistic.
Use discovery_1214.py and trialset_1214.plan for live three-valued predictions.
"""
from trialset_1214 import plan
import sys,json

def freeze(family,discovery,output):
    _,rows,source=plan(family,discovery)
    data=dict(schema='dcat.site_prediction.v1',scope='A2 TP2 EP2 dummy',source=source.name,
              qualification_granted=False,rows=rows)
    with open(output,'xb') as f:f.write((json.dumps(data,sort_keys=True)+'\n').encode())

if __name__=='__main__':freeze(*sys.argv[1:])
