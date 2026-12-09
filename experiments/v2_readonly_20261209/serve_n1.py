import engine_probe
engine_probe.install()
import serve
serve.EXTENSION = 'n1_probe.N1Extension'

if __name__ == '__main__':
    serve.main()
