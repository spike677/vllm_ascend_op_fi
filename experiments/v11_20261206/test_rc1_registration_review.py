import copy,hashlib,unittest
from rc1_registration_review import environment,combine


def fixture():
    source='a'*64;image='sha256:'+'b'*64
    audit=dict(exit_code=0,ranks=[dict(rank=r,ok=True,value=dict(owner=None,recovery_required=False,**{k:0 for k in
          ('active_hooks','method_pins','snapshots','pending','kv_leases','native_regions','hccl_state','hccl_buffer_bytes')})) for r in (0,1)])
    driver='DriverVersion=25.5.0.b060\n'
    doc=dict(source_manifest_sha256=source,image=image,
        actual_group=[dict(rank=r,ok=True,value=dict(members=[0,1],local_rank=r)) for r in (0,1)],idle_audit=audit,
        devices=[dict(PathOnHost='/dev/davinci'+str(r)) for r in (2,5)],
        npu_info=dict(returncode=0,stdout='Ascend 910B4'),board=[dict(returncode=0,stdout='NPU ID: '+str(card)+'\nChip Type: Ascend\nChip Name: 910B4\nChip Version: V1\nBoard ID: 0x11\nFirmware Version: 7.8.0.5.201\n') for card in (2,5)],
        versions={'/usr/local/Ascend/driver/version.info':dict(text=driver,sha256=hashlib.sha256(driver.encode()).hexdigest()),
                  '/usr/local/Ascend/firmware/version.info':dict(status='NOT_PRESENT')},
        mounts=[dict(Destination=p,RW=False) for p in ('/model','/candidate','/baseline','/usr/local/Ascend/driver')]+
               [dict(Destination='/cann/'+p,RW=False,sha256='c'*64) for p in ('libascendcl.so','libruntime.so')],
        native=dict(NATIVE=dict(sha256='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'),
                    HCCL=dict(sha256='379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17')))
    installed=dict(source_manifest_sha256=source,model_artifact_manifest_sha256='d'*64,software={},python='3.12',platform='aarch64')
    return doc,installed,['docker','run',image],source


class RegistrationReviewTests(unittest.TestCase):
    def test_readonly_identity_does_not_grant_qualification(self):
        self.assertFalse(environment(*fixture())['qualification_granted'])

    def test_drift_missing_rank_and_unrestored_state_are_rejected(self):
        for kind in ('image','source','rank','dirty','native','writable','overlay','board','firmware','driver','card'):
            doc,installed,launch,source=fixture()
            if kind=='image':doc['image']='sha256:'+'f'*64
            elif kind=='source':installed['source_manifest_sha256']='f'*64
            elif kind=='rank':doc['actual_group'].pop()
            elif kind=='dirty':doc['idle_audit']['ranks'][1]['value']['native_regions']=1
            elif kind=='native':doc['native']['NATIVE']['sha256']='f'*64
            elif kind=='writable':doc['mounts'][0]['RW']=True
            elif kind=='overlay':doc['mounts'].pop()
            elif kind=='board':doc['board'][1]['returncode']=1
            elif kind=='firmware':doc['board'][1]['stdout']=doc['board'][1]['stdout'].replace('Firmware Version: 7.8.0.5.201','Firmware Version: ')
            elif kind=='driver':doc['versions']['/usr/local/Ascend/driver/version.info']['text']+='changed'
            else:doc['devices'][0]['PathOnHost']='/dev/davinci3'
            with self.subTest(kind=kind),self.assertRaises(ValueError):environment(doc,installed,launch,source)

    def test_incomplete_or_changed_source_cannot_enter_combined_review(self):
        daily=dict(status='ALL_30_DAILY_BITWISE_EQUAL',records=[dict(name=str(i),status='BITWISE_DAILY_EQUIVALENCE_PASSED',c23_source_manifest_sha256='a'*64,full_logits_compared=True,normalization_used=False) for i in range(30)],source_manifest_sha256='a'*64)
        mapping=dict(public_count=65,internal_count=67,records=[dict(public_name='missing')])
        window=dict(status='WINDOW_REVIEW_PASSED',source_manifest_sha256='a'*64,environment=dict(identity={}),deployment={},records=[])
        with self.assertRaisesRegex(ValueError,'PUBLIC_COVERAGE'):combine([window],mapping,daily,'a'*64)
        wrong=copy.deepcopy(window);wrong['source_manifest_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'WINDOW_IDENTITY'):combine([wrong],mapping,daily,'a'*64)
        drift=copy.deepcopy(window);drift['environment']['identity']['image']='other'
        with self.assertRaisesRegex(ValueError,'DEPLOYMENT_IDENTITY_CHANGED'):combine([window,drift],mapping,daily,'a'*64)
        changed=copy.deepcopy(daily);changed['records'][0]['normalization_used']=True
        with self.assertRaisesRegex(ValueError,'DAILY_ITEM'):combine([window],mapping,changed,'a'*64)


if __name__=='__main__':unittest.main()
