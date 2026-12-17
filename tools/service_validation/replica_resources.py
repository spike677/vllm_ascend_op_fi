"""Private IPC budget for Qwen4 W4A8 DP2 discovery on the two-card lab node."""
GIB = 1 << 30
# One shared table across both engines, observed in qdpc50. Scales stay on NPU.
PLE_BYTES = 20480458752
SIZE = 32 * GIB


def private_shm(argv, variant):
    if (variant != 'q4' or argv.count('--shm-size') != 1 or
            any(s.startswith(('--ipc', '--shm-size=')) for s in argv) or
            any(':/dev/shm' in s for s in argv)):
        raise ValueError('DP2_IPC_SCOPE')
    pos = argv.index('--shm-size') + 1
    if argv[pos:pos+1] != ['8g']:
        raise ValueError('DP2_IPC_TEMPLATE')
    argv[pos] = str(SIZE // GIB) + 'g'
    return SIZE


def attest(fs):
    size, free = fs.f_frsize * fs.f_blocks, fs.f_frsize * fs.f_bavail
    if size != SIZE or not PLE_BYTES < free <= size:
        raise ValueError('DP2_IPC_CAPACITY')
    return dict(size=size, available=free, shared_ple=PLE_BYTES)
