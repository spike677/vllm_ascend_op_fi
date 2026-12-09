"""Expose fixture/test namespaces, while keeping product imports installed-only."""
import pathlib
import sys
import types


def main(root):
    root = pathlib.Path(root).resolve()
    for name in ('tools', 'experiments'):
        module = types.ModuleType(name)
        module.__path__ = [str(root / 'source' / name)]
        sys.modules[name] = module
    sys.path.insert(0, str(root / 'source/experiments/v11_20261206'))
    import installed_check
    installed_check.main(root)


if __name__ == '__main__':
    main(sys.argv[1])
