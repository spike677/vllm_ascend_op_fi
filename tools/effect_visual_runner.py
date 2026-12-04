"""Visual three-cycle development bridge to the existing product facade."""
import base64,hashlib,io
from pathlib import Path


def fixture_images():
    # The test pack may carry these exact deterministic fixtures so the
    # lightweight host collector needs no Pillow or device dependencies.
    packed=Path(__file__).with_name('visual-fixtures.json')
    if packed.exists():
        import json
        data=json.loads(packed.read_bytes());images=data['images'];identities=data['identities']
        if len(images)!=3 or len(identities)!=3:raise ValueError('VISUAL_FIXTURE_COUNT')
        for image,identity in zip(images,identities):
            raw=base64.b64decode(image.split(',',1)[1],validate=True)
            if not image.startswith('data:image/png;base64,') or hashlib.sha256(raw).hexdigest()!=identity['encoded_sha256']:
                raise ValueError('VISUAL_FIXTURE_SHA')
        return images,identities
    from PIL import Image
    from fault_injection.vision_input import deterministic_image
    images=[];identities=[]
    for shift in (0,23,47):
        if shift==0:image,_=deterministic_image()
        else:
            image=Image.new('RGB',(64,64))
            image.putdata([((x*4+shift)%256,(y*4+shift)%256,((x+y)*3+shift)%256)
                           for y in range(64) for x in range(64)])
        buf=io.BytesIO();image.save(buf,format='PNG');raw=buf.getvalue()
        images.append('data:image/png;base64,'+base64.b64encode(raw).decode())
        identities.append(dict(pixel_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                               encoded_sha256=hashlib.sha256(raw).hexdigest()))
    return images,identities


def run(ex,client_factory,boot,*,mechanism,actual,source_sha,root):
    from product_http_probe import visual_effect_reply
    from tools.effect_raw_questions import manifest
    from tools.effect_raw_adapter import ScalarCollector
    from tools.product_effect_adapter import ProductAdapter
    from tools.product_effect_probe import run as probe,summarize,verify,canonical
    from tools.effect_consistency import review_files
    from tools.extract_registration_record import DEPLOYMENT
    images,image_ids=fixture_images();questions=manifest(True)
    identity={k:actual.get(k) for k in DEPLOYMENT}
    identity.update(mechanism=mechanism,source_manifest_sha256=source_sha,api_logprob_keys='token_id',
                    effect_image_pixel_sha256=[i['pixel_sha256'] for i in image_ids[1:]])
    def sender(prompts,sampling):return visual_effect_reply(ex,prompts,sampling,images,image_ids)
    def collector(session):
        return ScalarCollector(boot,session,mechanism=mechanism,implementation_sha256=source_sha,
            questions=questions,output=root/('EFFECT-RAW-'+mechanism+'-'+session.owner+'-cycle'+str(session.effect_cycle)+'.json'),
            visual=True)
    target=root/('effect_'+mechanism+'.json')
    result=probe(ProductAdapter(client_factory,sender,identity,scalar_collector_factory=collector,consistency_contract=True),
        [q['prompt'] for q in questions['questions']],checkpoint=lambda raw:target.write_bytes(canonical(raw)+b'\n'))
    from tools.effect_service_session import finish_or_defer
    pending=finish_or_defer(result,target)
    if pending is not None:return pending
    result['consistency_review']=review_files(result);raw=canonical(result)+b'\n';target.write_bytes(raw)
    page=summarize(result,raw);verify(page)
    pagefile=root/('effect_'+mechanism+'_page.json');pagefile.write_bytes(canonical(page)+b'\n')
    return dict(status=result['consistency_review']['status'],raw=dict(path=str(target),sha256=hashlib.sha256(raw).hexdigest()),
        page=dict(path=str(pagefile),sha256=hashlib.sha256(pagefile.read_bytes()).hexdigest()),
        qualification_granted=False,scope='DEVELOPMENT_ONLY_FINAL_IDENTITY_REGRESSION_REQUIRED')
