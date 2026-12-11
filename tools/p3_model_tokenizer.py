"""Bind long-prompt token IDs to the actual read-only model before serving starts."""
import hashlib,json,sys
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare(model,root,factory=None):
    model=Path(model);root=Path(root);path=root/'validation.json';value=json.loads(path.read_bytes())
    if '8k' not in value['profiles']:return
    selection=json.loads((root/'model-selection.json').read_bytes())
    assert sha(model/'config.json')==selection['config_sha256'],'TOKENIZER_MODEL_CONFIG_CHANGED'
    request_path=root/'rope8k-tokenize-request.json';request=json.loads(request_path.read_bytes())
    assert isinstance(request['prompt'],str) and request.get('add_special_tokens') is True,'TOKENIZER_REQUEST_UNREVIEWED'
    if factory is None:
        from transformers import AutoTokenizer
        factory=AutoTokenizer.from_pretrained
    tokenizer=factory(str(model),trust_remote_code=True,local_files_only=True)
    tokens=tokenizer.encode(request['prompt'],add_special_tokens=True)
    limit=value['profiles']['8k']['request']['max_tokens']
    vocabulary_size=len(tokenizer)
    assert isinstance(tokens,list) and all(type(t) is int and 0<=t<vocabulary_size for t in tokens),'TOKENIZER_IDS_INVALID'
    assert 4096<len(tokens)<=8184 and len(tokens)+limit<=8192,'TOKENIZER_REAL_THRESHOLD_OR_CONTEXT'
    before=path.read_bytes();(root/'validation-before-model-tokenizer.json').write_bytes(before)
    value['profiles']['8k']['request']['prompt']=tokens
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    files={p.name:sha(p) for p in model.iterdir() if p.is_file() and (p.name.startswith(('tokenizer','special_tokens','vocab','merges','chat_template')) or p.name=='config.json')}
    record=dict(model=selection['model'],model_config_sha256=selection['config_sha256'],tokenizer_type=type(tokenizer).__module__+'.'+type(tokenizer).__qualname__,
        files=files,request_sha256=sha(request_path),count=len(tokens),tokens=tokens,vocabulary_size=vocabulary_size,
        validation_before_sha256=hashlib.sha256(before).hexdigest(),validation_sha256=sha(path),model_modified=False)
    (root/'model-tokenizer-proof.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='tokens'}))

if __name__=='__main__':prepare(sys.argv[1],sys.argv[2])
