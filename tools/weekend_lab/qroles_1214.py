"""Sequential single-site trials on Qwen4 only."""
from qkv_1214 import build,launch,sys
if __name__=='__main__':launch(*build(*sys.argv[1:3]))
