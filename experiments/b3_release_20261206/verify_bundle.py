"""Read a standalone release ZIP, not the source checkout, and verify its evidence."""
import argparse,hashlib,io,json,tarfile,zipfile


def sha(data):return hashlib.sha256(data).hexdigest()


def verify(path):
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        assert len(names)==len(set(names)) and all(not n.startswith('/') and '..' not in n.split('/') for n in names)
        manifest=json.loads(z.read('manifest.json'))
        assert set(names)==set(manifest)|{'manifest.json','SHA256SUMS'}
        for n,h in manifest.items():assert sha(z.read(n))==h,n
        sums=z.read('SHA256SUMS').decode().splitlines()
        expected={n:h for h,n in (line.split('  ',1) for line in sums)}
        assert expected==dict(manifest,**{'manifest.json':sha(z.read('manifest.json'))})
        release=json.loads(z.read('release.json'));source=release['source_manifest_sha256']
        source_raw=z.read('candidate/source-manifest.json');assert sha(source_raw)==source
        source_files=json.loads(source_raw)
        cpu=json.loads(z.read('candidate/cpu.json'))
        assert cpu['status']=='PASSED' and cpu['files']==source_files and cpu['source_manifest_sha256']==source
        with tarfile.open(fileobj=io.BytesIO(z.read('candidate/input.tar.gz'))) as ar:
            for n,h in source_files.items():assert sha(ar.extractfile('source/'+n).read())==h,n
        wheel_name=next(n for n in names if n.startswith('candidate/') and n.endswith('.whl'))
        with zipfile.ZipFile(io.BytesIO(z.read(wheel_name))) as wheel:
            for n,h in source_files.items():
                if n.startswith(('fault_injection/b3/','dcatpfi_tools/','src/')):assert sha(wheel.read(n.removeprefix('src/')))==h,n
        for n,h in json.loads(z.read('checks/dependencies.json')).items():assert sha(z.read('baseline/wheels/'+n))==h,n
        assert sha(z.read('native/libdcat_postwrite.so'))=='d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'
        for name in ('cpu-container.json','no-device.json'):
            receipt=json.loads(z.read('checks/final-'+name))
            assert receipt['status']=='PASSED' and receipt['source_manifest_sha256']==source
        rows=json.loads(z.read('screenshot-ready.json'))['items']
        assert len(rows)==release['ready_count'] and len({r['name'] for r in rows})==len(rows)
        original_cache={}
        for r in rows:
            assert r['status']=='PASSED' and r['qualification_granted'] is False
            evidence=z.read(r['review_path']);assert sha(evidence)==r['review_sha256']
            proof=json.loads(evidence);assert proof['status']=='PASSED' and proof['measurement_enabled'] is False
            assert proof['source_manifest_sha256']==r['tested_source_manifest_sha256']
            if proof['source_manifest_sha256']!=source:
                migration=json.loads(z.read(r['migration_path']))
                assert migration['from_source']==proof['source_manifest_sha256'] and migration['to_source']==source
                assert r['name'] in migration['unchanged_daily_items']
            request_raw=z.read('requests/'+r['name']+'.json')
            assert sha(request_raw)==r['request_sha256']
            body=json.loads(request_raw)
            assert body['max_tokens']==r['screenshot_max_tokens'] and body['max_tokens'] in (4,8) and body['seed']==42 and 'request_id' not in body
            archive=next(n for n in names if n.startswith('originals/') and '-'+r['source_window']+'-' in n)
            if archive not in original_cache:
                selected={};seen=set()
                with tarfile.open(fileobj=io.BytesIO(z.read(archive)),mode='r|gz') as ar:
                    for member in ar:
                        assert member.name not in seen;seen.add(member.name)
                        if member.isfile() and member.name.endswith(('/review.json','/baseline/0-4.json','/baseline/0-8.json','/fault/0-4.json','/fault/0-8.json')):
                            selected[member.name]=ar.extractfile(member).read()
                original_cache[archive]=selected
            original_files=original_cache[archive];prefix=r['source_window']+'/'+r['original_folder']+'/'
            assert sha(original_files[prefix+'review.json'])==r['review_sha256']
            token=str(body['max_tokens'])
            base=json.loads(original_files[prefix+'baseline/0-'+token+'.json'])
            fault=json.loads(original_files[prefix+'fault/0-'+token+'.json'])
            original=dict(base['request']);original.pop('request_id',None)
            assert original==body
            assert fault['response'].get('status')=='NONFINITE_RESULT' or base['response'].get('choices')!=fault['response'].get('choices')
            for count in (4,8):
                sequence=z.read('requests/'+r['name']+'-'+str(count)+'.json')
                assert sha(sequence)==r['sequence_sha256'][str(count)]
                original=json.loads(original_files[prefix+'baseline/0-'+str(count)+'.json'])['request']
                original.pop('request_id',None);assert json.loads(sequence)==original
        if release['candidate']=='c22':
            proof=json.loads(z.read('checks/row26-release-review.json'));assert proof['status']=='PASSED' and all(proof['checks'].values())
        return dict(status='PASSED',candidate=release['candidate'],source_manifest_sha256=source,source_files=len(source_files),ready_count=len(rows),zip_sha256=sha(open(path,'rb').read()),standalone_zip_verified=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('zip');a=p.parse_args();print(json.dumps(verify(a.zip)))
