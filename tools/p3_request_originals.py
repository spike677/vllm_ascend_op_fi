"""Pinned request/reference records, independent of retired server directories."""
from pathlib import Path
import gzip,hashlib,json

SOURCE_SHA='5da483632132231cbaefd5141cc67be6056a855915da037f22af7e7172c78db8'
SOURCE_WINDOWS=('w48','w49')

def load(directory):
    with gzip.open(Path(directory)/'p3-request-originals.json.gz','rb') as stream:
        raw=stream.read(2009105)
    if len(raw)!=2009104 or hashlib.sha256(raw).hexdigest()!=SOURCE_SHA:
        raise ValueError('P3_REQUEST_ORIGINALS_SHA_CHANGED')
    result=json.loads(raw)
    if len(result)!=21 or any(not row.get('requests') for row in result.values()):
        raise ValueError('P3_REQUEST_ORIGINALS_SCHEMA')
    return result

VALIDATION_SHA='415c0376c748d9473bf1d1aeb6216b56f067c9f6547c62ee1da620db1a7b4f0d'

def validation_files(directory):
    with gzip.open(Path(directory)/'p3-validation-originals.json.gz','rb') as stream:
        raw=stream.read(8000000)
    if hashlib.sha256(raw).hexdigest()!=VALIDATION_SHA:raise ValueError('P3_VALIDATION_ORIGINALS_SHA_CHANGED')
    return json.loads(raw)
