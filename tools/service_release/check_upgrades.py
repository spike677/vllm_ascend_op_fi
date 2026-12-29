"""Exercise upgrades from the two archived field kits, never installed on the host."""
import argparse
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from .install_check import digest, exercise, need


def field_upgrade(current, baseline, archive, *, paired_binding=None):
    """Bind the exact ZIP before extracting only its base wheel and legacy overlay."""
    raw = archive.read_bytes()
    need(archive.name == baseline['name'] and digest(raw) == baseline['sha256'], 'KIT_IDENTITY')
    with tempfile.TemporaryDirectory(prefix='dcat-old-') as tmp, ZipFile(io.BytesIO(raw)) as source:
        def wheel(prefix):
            match, = (name for name in source.namelist()
                      if name.endswith('.whl') and Path(name).name.startswith(prefix))
            path = Path(tmp)/Path(match).name
            path.write_bytes(source.read(match))
            return path
        old = wheel('demoncatpfi-')
        overlay = wheel('dcatpfi_b3_candidate-')
        result = exercise(current.resolve(strict=True), old, overlay=overlay, paired_binding=paired_binding)
    result.update(kit=archive.name, archive=baseline['sha256'], upgrade_check=digest(Path(__file__).read_bytes()))
    return result


def check_kits(current, directory, *, paired_binding=None):
    report = {}
    for model in ('q4','v41'):
        baseline = json.loads((directory/'upgrade19'/(model+'-baseline.json')).read_bytes())
        report[model] = field_upgrade(current, baseline, directory/'field18'/baseline['name'],
                                      paired_binding=paired_binding)
    need(report['q4']['archive'] != report['v41']['archive'], 'DUPLICATE_KIT')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('current', type=Path)
    parser.add_argument('archive_directory', type=Path)
    parser.add_argument('--paired-binding',type=Path)
    args = parser.parse_args()
    print(json.dumps(check_kits(args.current, args.archive_directory,paired_binding=args.paired_binding), sort_keys=True, indent=2))
