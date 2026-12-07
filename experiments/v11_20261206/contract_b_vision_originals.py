"""Same sealed c22 images, chat template, prompts and full-logit comparisons."""
import base64
import hashlib
import time
import uuid
import urllib.request
from contract_b_module_window import load,sha,normalized,rpc
from contract_b_quant_cases import C22_SHA,flatten_output as flatten
import contract_readonly_window as w

IMAGE_SHA='ff724b9768113616b5f6265d58b92706c19ab397dcd6128f08b682074e3c66b8'
NAMES=('vision.compute_precision','vision.input_quant','vision.operand_quant','vision.spatial_padding','vision.output_gain')

def originals():
    result={};manifests={}
    for name in NAMES:
        source=w.BASE/'rc1-acceptance-20261206'/('a06' if name in ('vision.input_quant','vision.operand_quant') else 'a19')
        root=source/'daily-comparison'/name.replace('.','_');review=load(root/'review.json')
        assert review['status']=='PASSED' and review['source_manifest_sha256']==C22_SHA
        manifest=load(source/'SHA256SUMS.json');manifests[source.name]=dict(sha256=sha(source/'SHA256SUMS.json'))
        for file in root.rglob('*.json'):assert sha(file)==manifest[str(file.relative_to(source))]
        requests={};stages={}
        for stage in ('baseline','fault','restored'):
            stages[stage]=[normalized(row) for row in load(root/stage/'summary.json')];assert len(stages[stage])==16
            requests[stage]=[]
            for i in range(8):
                for n in (4,8):
                    body=load(root/stage/('%s-%s.request.json'%(i,n)));body.pop('request_id',None)
                    assert body['seed']==42 and body['temperature']==0 and body['max_tokens']==n
                    images=[c['image_url']['url'] for m in body['messages'] for c in m['content'] if c['type']=='image_url']
                    assert len(images)==1 and hashlib.sha256(base64.b64decode(images[0].split(',',1)[1])).hexdigest()==IMAGE_SHA
                    # Historical AcceptanceVision.post added this after its raw
                    # request was saved. Preserve the actual submitted template.
                    body['chat_template_kwargs']={'enable_thinking':False};requests[stage].append(body)
        assert requests['baseline']==requests['fault']==requests['restored']
        result[name]=dict(root=str(root),batch=False,requests=requests['baseline'],stages=stages,
            image_sha256=IMAGE_SHA,review_sha256=sha(root/'review.json'))
    w.save('c22-original-manifests-review.json',manifests);return result

def flatten_output(body):
    rows=flatten(body)
    for row in rows:
        for c in row['choices']:
            assert c['message'] is not None and isinstance(c['message'].get('content'),str)
            c['text']=c['message']['content'];c['message']=None
    return rows

def generate(folder,label,original):
    folder.mkdir(parents=True,exist_ok=True);rpc('measurement',{'enabled':True})
    body=dict(original,request_id='b-vision-'+uuid.uuid4().hex);rel=str(folder.relative_to(w.ROOT))+'/'
    request=urllib.request.Request('http://127.0.0.1:'+str(w.PORT)+'/reset_encoder_cache',data=b'{}',headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=30) as response:
        raw=response.read();assert response.status==200
        w.save(rel+label+'.cache-reset.json',dict(status=response.status,sha256=hashlib.sha256(raw).hexdigest()))
    w.save(rel+label+'.request.json',body);started=time.monotonic()
    response=w.request('/v1/chat/completions',body,timeout=300);w.save(rel+label+'.response.json',response)
    prefix='chatcmpl-'+body['request_id'];rows=rpc('evidence',{'request_id':prefix});w.save(rel+label+'.evidence.json',rows)
    from dcatpfi_tools.b3_inject_proof import output_fingerprint
    proof=output_fingerprint(response,rows,(0,1),request_id=prefix,expected_choices=1)
    result=flatten_output(proof['result']);w.save(rel+label+'.review.json',dict(result=result,seconds=time.monotonic()-started));return result
