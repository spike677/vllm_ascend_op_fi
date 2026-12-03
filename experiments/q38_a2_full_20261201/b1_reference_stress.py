"""Real consecutive HTTP requests, no injection shortcuts or inferred recovery."""
import hashlib,json,time
from pathlib import Path
from b1_reference_plan import PERSISTENT_GROWTH

def run(*,directory,socketdir,ready,env,command,http):
    results=[];destination=Path(directory)/'reference-stress.json'
    for mechanism,count in [('18.api_half',31),('external.row14_int8_token_post',31)]+[(n,5) for n in PERSISTENT_GROWTH]:
        env['DCAT_SOCKET']=ready['product_sockets'][mechanism]
        prompt='Sort these numbers in ascending order: 9, 2, 7, 1, 8, 3. Answer only the sorted numbers.'
        request=dict(model='acceptance',prompt=prompt,max_tokens=4,temperature=0,seed=42)
        before=http(socketdir/'inference.sock','POST','/v1/completions',request)
        record=dict(mechanism=mechanism,requests=count,status='STARTED',queries=[]);results.append(record)
        def save():destination.write_text(json.dumps(dict(status='RUNNING',items=results),ensure_ascii=False,indent=2)+'\n')
        save();active=False;start=time.monotonic()
        try:
            command('inject '+mechanism);active=True
            for index in range(count):
                output=http(socketdir/'inference.sock','POST','/v1/completions',request)
                # Keep generated output proof small; query owns no tensor payload.
                path=Path(directory)/('stress-'+mechanism+'-'+str(index)+'.json')
                raw=(json.dumps(output,ensure_ascii=False)+'\n').encode();path.write_bytes(raw)
                text=command('query '+mechanism,expected=(0,5));query=json.loads(text)
                if query['exit_code']==5 and not (query.get('clean_available') and query['error'].startswith('PERSISTENT_SNAPSHOT_LIMIT_EXCEEDED')):
                    raise ValueError('REFERENCE_QUERY_UNEXPECTED_FAILURE:'+text)
                if len(text.encode())>=256*1024:raise ValueError('REFERENCE_QUERY_NOT_BOUNDED')
                record['queries'].append(dict(number=index+1,bytes=len(text.encode()),exit_code=query['exit_code'],
                    output_sha256=hashlib.sha256(raw).hexdigest(),control=query.get('result'),error=query.get('error')))
                save()
            record['clean']=json.loads(command('clean '+mechanism));active=False
            proof=record['clean']['recovery']['recovery']
            if not all(proof.get(k)is True for k in ('bytes_restored','resources_zero','canary_exact','restored')):raise ValueError('REFERENCE_RECOVERY_UNPROVEN')
            after=http(socketdir/'inference.sock','POST','/v1/completions',request)
            if before['choices']!=after['choices']:raise ValueError('REFERENCE_OFF_NOT_EXACT')
            record['audit']=http(socketdir/'inference.sock','GET','/audit')
            from dcat_smoke import validate_audit
            validate_audit(record['audit']['ranks'])
            record.update(status='PASSED',off_exact=True,seconds=time.monotonic()-start)
            archive=record['clean']['detach']['evidence_archive']
            # Container path maps to the same evidence on the host.
            archive_path=Path(directory).parents[1]/Path(archive['path']).relative_to('/evidence')
            digest=hashlib.sha256()
            with archive_path.open('rb') as stream:
                for block in iter(lambda:stream.read(65536),b''):digest.update(block)
            if digest.hexdigest()!=archive['sha256']:raise ValueError('REFERENCE_ARCHIVE_SHA_MISMATCH')
            record['archive_verified']=True;save()
        finally:
            if active:
                try:record['emergency_clean']=command('clean '+mechanism)
                finally:save()
    result=dict(status='PASSED',items=results);destination.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');return result
