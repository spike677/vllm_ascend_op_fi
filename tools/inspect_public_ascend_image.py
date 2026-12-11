"""Read anonymous public image metadata only; no layer download or credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import urllib.error
import urllib.parse
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag', choices=('v0.32.0rc1', 'qwen4-35b-a3b',
        'v0.26.0rc1', 'v0.26.0rc1-a3', 'v0.30.0.post2', 'v0.30.0.post2-a3'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = 'https://quay.io/v2/ascend/vllm-ascend/'
    token = None
    def get(suffix):
        nonlocal token
        headers = {'Accept': 'application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json'}
        if token:
            headers['Authorization'] = 'Bearer '+token
        try:
            with urllib.request.urlopen(urllib.request.Request(base+suffix, headers=headers), timeout=90) as response:
                return response.read(), dict(response.headers)
        except urllib.error.HTTPError as error:
            if error.code != 401 or token:
                raise
            auth = dict(re.findall(r'(\w+)="([^"]+)"', error.headers['WWW-Authenticate']))
            query = urllib.parse.urlencode({k: v for k, v in auth.items() if k != 'realm'})
            with urllib.request.urlopen(auth['realm']+'?'+query, timeout=30) as response:
                token = json.load(response)['token']
            return get(suffix)
    index, headers = get('manifests/'+args.tag)
    (args.output/'index.json').write_bytes(index)
    index_hash = 'sha256:'+hashlib.sha256(index).hexdigest()
    if headers.get('Docker-Content-Digest'):
        assert headers['Docker-Content-Digest'] == index_hash
    value = json.loads(index)
    if 'manifests' in value:
        matches = [row for row in value['manifests'] if row.get('platform',{}).get('architecture') == 'arm64' and row['platform'].get('os') == 'linux']
        assert len(matches) == 1
        manifest_hash = matches[0]['digest']
        manifest, _ = get('manifests/'+manifest_hash)
        assert 'sha256:'+hashlib.sha256(manifest).hexdigest() == manifest_hash
    else:
        manifest_hash = index_hash; manifest = index
    (args.output/'manifest.json').write_bytes(manifest)
    value = json.loads(manifest)
    config, _ = get('blobs/'+value['config']['digest'])
    assert 'sha256:'+hashlib.sha256(config).hexdigest() == value['config']['digest']
    (args.output/'config.json').write_bytes(config)
    summary = dict(image='quay.io/ascend/vllm-ascend:'+args.tag, index_digest=index_hash,
        arm64_manifest_digest=manifest_hash, config_id=value['config']['digest'],
        compressed_layer_bytes=sum(row['size'] for row in value['layers']),
        layer_count=len(value['layers']), layers_downloaded=False,
        rootfs_diff_ids=json.loads(config)['rootfs']['diff_ids'])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'rootfs_diff_ids'}))


if __name__ == '__main__':
    main()
