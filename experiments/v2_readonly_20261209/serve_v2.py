"""Ordinary kit API + readonly extension; imported in spawned EngineCore too."""
import engine_probe
engine_probe.install()
import serve
serve.EXTENSION = 'worker_probe.V2ReadonlyExtension'

if __name__ == '__main__':
    serve.main()
