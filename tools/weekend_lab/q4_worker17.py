"""Dedicated loopback field service only. Observe live rank identity before any install."""
import hashlib,json,os,secrets
from pathlib import Path
import torch
from qkv17 import QKV,get_tp_group
from q4_field17 import require

class Field(QKV):
    def field_identity17(self):
        require(__debug__ and os.environ.get('DCAT_POSITION_ADMIN')=='qkv17','DEDICATED_ONLY')
        identity=Path('/evidence/installed-identity.json').read_bytes()
        require(hashlib.sha256(identity).hexdigest()==os.environ['DCAT_ENVIRONMENT_IDENTITY_SHA256'],'IDENTITY_FILE')
        cfg=self.model_runner.vllm_config
        require(cfg.model_config.enforce_eager and not cfg.cache_config.enable_prefix_caching,'EXECUTION_PATH')
        require(str(cfg.model_config.model)=='/model','MODEL_PATH')
        group=get_tp_group()
        rank=int(self.rank)
        require(list(group.ranks)==[0,1] and int(group.rank_in_group)==rank,'TP2')
        require(not cfg.parallel_config.enable_expert_parallel,'EP_DISABLED')
        card=int(torch.npu.current_device())
        if not hasattr(self,'_field_boot17'):self._field_boot17=secrets.token_hex(16)
        return dict(rank=rank,pid=os.getpid(),tp=list(group.ranks),tp_rank=int(group.rank_in_group),
            ep=[rank],ep_enabled=False,boot=self._field_boot17,logical=card,
            hardware=torch.npu.get_device_name(card),max_seqs=cfg.scheduler_config.max_num_seqs,
            model_artifact_manifest_sha256=json.loads(identity)['model_artifact_manifest_sha256'],
            idle=not hasattr(self,'_qkv17'))

    def field_trial17(self,action,mode,owner,pin,expected):
        facts=self.field_identity17()
        require(facts['rank'] in (0,1) and len(expected)==2,'WORKER_LIST')
        pin_rank={k:v for k,v in expected[facts['rank']].items() if k not in ('device','host_pid')}
        if action!='close':require(facts==pin_rank,'WORKER_DRIFT')
        plan=json.loads(Path('/evidence/qkv-site.json').read_bytes())
        require(mode in plan['rows'],'NOT_IN_PROFILE')
        return QKV.qkv17(self,action,mode,owner,pin)

    def qkv17(self,*args,**kwargs):
        raise RuntimeError('FIELD_IDENTITY_REQUIRED')
