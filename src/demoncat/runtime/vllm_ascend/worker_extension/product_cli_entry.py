"""Legacy import path. CLI transport lives outside the Worker identity."""
from dcatpfi_tools.product import SCHEMA, LIMIT, invoke, main

if __name__ == '__main__':
    raise SystemExit(main())
