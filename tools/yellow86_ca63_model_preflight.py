"""Read-only full model hash inventory, with ten-shard receipt cross-check."""
import argparse
import hashlib
import json
import pathlib

EXPECTED = {
    'config.json': '191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab',
    'quant_model_description.json': 'd3725f719225567a6cd0fd3e340860082e36c3643dfe0f32d64e3172547bf793',
    'quant_model_weights.safetensors.index.json': '512d41c5403b1fe0a65861ffe70da9a84a1e93a534e132fd31a01fdc32844ae9',
    'generation_config.json': 'e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e',
    'tokenizer_config.json': 'b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27',
    'README.md': 'ca5fee06c31e9a71b558bfcf7aa40942df59a78f6a730c905c3dda08ca84792a',
}
SHARDS = {
    '500817339c96773da713ac0d99ca983122cb563e528593df3a8b330ed8648c11',
    'f0db5b077ce04009320791e4d781e84ce081c4412437af8ed34c8695fdd5baa9',
    '7d913af1f62f996e076a9a19a1a9e34c0ac3bbec2119a06b5bd23df1ae4e8c06',
    'ce492366d1902004aaf2e1bfaddf758c6534e6fea00833d77c11c2c277f01392',
    '6866cf8adcccc4cc6a00e74bc025f1a774fb52103b70f2674d0288272951a733',
    '1166401c565f47119176b0bb93bbd9fe4f66850e7bc49aabfeba49a20d0c5175',
    '1e22bff91476ac31fd41fa6c5b6772286cacb458fcb0b13cd0d401d15504cf42',
    'b11d51a9214229b57daf5b076a85d0fc330e24d814c9e58e1fcc94707f80a74c',
    '10311cdef6e5c917c29fc5adbbea5e440dbe30ff1614d56466f285ef2c22950b',
    '54432100b68ff2f5cd362ec5fd5e798bfd259c2a67da75db00d42b310922b732',
}


def inventory(model):
    files = {}
    for path in sorted(model.rglob('*')):
        if not path.is_file():
            continue
        before = path.stat()
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'MODEL_CHANGED_DURING_HASH'
        files[path.relative_to(model).as_posix()] = dict(bytes=before.st_size, sha256=digest.hexdigest())
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=pathlib.Path)
    parser.add_argument('output', type=pathlib.Path)
    args = parser.parse_args()
    model = args.model.resolve()
    assert model.is_dir()
    assert not args.output.resolve().is_relative_to(model), 'OUTPUT_MUST_BE_OUTSIDE_READONLY_MODEL'
    files = inventory(model)
    mismatches = [name for name, digest in EXPECTED.items() if files.get(name, {}).get('sha256') != digest]
    index = json.loads((model / 'quant_model_weights.safetensors.index.json').read_bytes())
    shards = sorted(set(index['weight_map'].values()))
    assert all((model / name).resolve().is_relative_to(model) for name in shards), 'INDEX_PATH_ESCAPE'
    digests = [files.get(name, {}).get('sha256') for name in shards]
    shard_match = len(shards) == 10 and len(set(digests)) == 10 and set(digests) == SHARDS
    # The text receipt did not supply shard filenames: compare the complete
    # digest set, while recording actual index filename -> digest mapping.
    result = dict(status='PASSED' if not mismatches and shard_match else 'IDENTITY_MISMATCH',
                  files=files, shard_files=shards, mismatches=mismatches,
                  ten_shard_digest_set_matches_receipt=shard_match,
                  source='Yellow text receipt; actual raw archives still pending')
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status=result['status'], files=len(files), shards=len(shards), mismatches=mismatches)))
    if result['status'] != 'PASSED':
        raise SystemExit(4)


if __name__ == '__main__':
    main()
