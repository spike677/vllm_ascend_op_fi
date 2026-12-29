"""Pin a private, initially unarmed installation. Does not launch vLLM or issue any grant."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def plugins():
    entries=[e for d in metadata.distributions() for e in d.entry_points if e.group.startswith("vllm.")]
    native={e.name for e in entries if e.module.split(".")[0] in ("vllm","vllm_ascend")}
    others={e.name for e in entries if e.module.split(".")[0] not in ("vllm","vllm_ascend")}
    allowed=native-others-{"dcatpfi_service"}
    declared=os.environ.get("VLLM_PLUGINS")
    if declared:
        require(set(declared.split(",")) <= allowed, "UNREVIEWED_PLUGIN")
        return declared
    return ",".join(sorted(allowed)) or "__no_vllm_plugins__"


def materialize(base, kit, root, raw, args, framework):
    require(sha256(raw).hexdigest()==kit["model_sha256"],"RELEASE_DRIFT")
    sampling=kit.get("head_delivery_sample")
    require(sampling in (None,"first_selected_v1"),"HEAD_DELIVERY_SCHEMA")
    root.mkdir(mode=0o700)
    root.joinpath("lease").touch(mode=0o600,exist_ok=False)
    local=root/"q4.model.json"
    local.write_bytes(raw)
    local.chmod(0o400)
    (root/"serve-argv.json").write_text(json.dumps(args,ensure_ascii=False)+"\n",encoding="utf-8")
    env=dict(DCAT_SERVICE_PROFILE="q4",DCAT_DEDICATED_DP="isolated-q4-2x2",
        DCAT_EP_DETAIL="acceptance",DCAT_QSA_AXIS="acceptance",
        DCAT_MODEL_FILE=str(local),DCAT_MODEL_SHA256=kit["model_sha256"],
        DCAT_DISCOVERY_RUN_ID=root.name,DCAT_SERVICE_SOCKET=str(root/"control.sock"),
        DCAT_SERVICE_TRIAL_FILE=str(root/"permit.json"),DCAT_TESTER_KEY=secrets.token_hex(32),
        DCAT_B3_OPERATIONS=str(root/"operations"),VLLM_PLUGINS=framework,
        Q4_KIT=str(base),Q4_RUN=str(root),Q4_INSTALLED=kit["installed"])
    if sampling is not None:
        env['DCAT_HEAD_DELIVERY_SAMPLE']='1'
    with (root/"session.env").open("x",encoding="utf-8",newline="\n") as stream:
        stream.write("umask 077\nunset DCAT_DEDICATED_TASK\n")
        for key,value in env.items():
            stream.write("export "+key+"="+shlex.quote(value)+"\n")
        stream.write("serve_args=("+shlex.join(args[2:])+")\n")
    (root/"session.env").chmod(0o600)


def launch_template(kit,model,port,tokens):
    # Keep old four-entry kits on their only reviewed budget. Selecting a
    # profile changes the one native option before the instance is created.
    allowed=kit.get('batch_limits',[4096])
    require(allowed in ([4096],[4096,8192]) and type(tokens) is int and tokens in allowed,
            "BATCH_PROFILE")
    args=list(kit["argv"])
    require(args[:3]==["vllm","serve","@MODEL@"] and args.count("@PORT@")==1
            and args.count("--max-num-batched-tokens")==1,"ARGUMENT_TEMPLATE")
    index=args.index("--max-num-batched-tokens")+1
    require(args[index]=="4096","BATCH_TEMPLATE")
    args[index]=str(tokens)
    args[2]=str(model)
    args[args.index("@PORT@")]=str(port)
    return args


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--port",required=True,type=int)
    parser.add_argument("--model-sha256",required=True)
    parser.add_argument("--max-num-batched-tokens",type=int,choices=(4096,8192),default=4096)
    ns=parser.parse_args()
    require(sys.flags.isolated and sys.platform=="linux" and ns.model.is_absolute()
            and ns.model.is_dir() and not any(c in str(ns.model) for c in "\r\n")
            and 0<ns.port<65536 and ns.port not in (8181,8182),"PRIVATE_PROFILE")
    require(not any(k.startswith("DCAT_") for k in os.environ)
            and not any(os.environ.get(k) for k in ("LD_PRELOAD","PYTHONPATH","VLLM_SERVER_DEV_MODE")),
            "INHERITED_SERVICE")
    os.umask(0o077)
    base=Path(__file__).resolve().parent
    kit=json.loads((base/"kit.json").read_bytes())
    require(ns.model_sha256==kit["model_sha256"],"INDEPENDENT_MODEL_ID")
    raw=(base/"q4.model.json").read_bytes()
    for key,digest in kit["files"].items():
        path=base/key
        require(path.resolve()==path and path.is_relative_to(base)
                and sha256(path.read_bytes()).hexdigest()==digest,"KIT_DRIFT")
    from dcatpfi_tools.service_install import installed_files
    require(installed_files()["sha256"]==kit["installed"],"INSTALL_DRIFT")
    check=subprocess.run([sys.executable,"-I","-B",base/"paired-accept.pyz","check-model",
        "--profile","q4","--input",base/"q4.model.json","--expected-sha256",ns.model_sha256,
        "--wheel",base/kit["wheel"],"--expected-wheel-sha256",kit["wheel_sha256"],
        "--metadata",ns.model],check=True,stdout=subprocess.PIPE)
    args=launch_template(kit,ns.model,ns.port,ns.max_num_batched_tokens)
    root=Path("/tmp")/secrets.token_hex(16)
    materialize(base,kit,root,raw,args,plugins())
    (root/"model-check.json").write_bytes(check.stdout)
    print(root)


if __name__=="__main__":
    main()
