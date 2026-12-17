"""Dedicated unarmed, single-sequence attention measurement.

Observe actual per-call operands, without manufacturing an extra forward or
replacing outputs. Only compact data summaries leave the Worker.
"""
import json
import os
import sys
import threading

import torch

from .quant import same
from .quant_squeeze_v2 import SqueezeV2, require, _hash
from .service_attention_snapshot import select_rows, qsa_record, mla_record
from .service_profiles import V41
from .service_qsa_cache import GBSA, NATIVE, same_views
from .service_qsa_input import OWNER
from .service_qsa_pages import integers
from .service_replay import query_start
from .service_v41_text import first_decoder


class AttentionSurvey:
    _bind = SqueezeV2._bind
    detach = SqueezeV2.detach

    def __init__(self, runner, identity, root, *, q4):
        require(identity['tp']==[0,1] and identity['measure'] and identity['eager']
                and identity['survey_only'] and identity['profile']==('q4-tp2' if q4 else 'v41-tp2-ep2')
                and os.environ.get('DCAT_SERVICE_PROJECTION_SURVEY')=='attention',
                'TRACE_ATTENTION_ONLY')
        self.pins=[]
        self.pending=self.thread=self.frame=None
        self.identity=identity
        self.calls=self.dropped=0
        self.failed=None
        self.marker=root/'survey-before.json'
        self.output=root/f"attention-{identity['rank']}.jsonl"
        self.output.touch(mode=0o600,exist_ok=False)
        self.sites={}
        try:
            if q4:
                module=runner.model.get_submodule(OWNER)
                self.sites[id(module)]=OWNER
                self._bind(module.impl, '_dispatch_qsa', self.qsa)
                for name in (GBSA,NATIVE):
                    self._bind(sys.modules[name], 'generic_block_sparse_attention', self.gbsa)
            else:
                layer=V41.index_source(runner.vllm_config.model_config.hf_text_config)
                suffix=V41.path.format(layer=layer)
                name,=[n for n,_ in runner.model.named_modules(remove_duplicate=False)
                       if n==suffix or n.endswith('.'+suffix)]
                path,block=first_decoder(runner)
                attention=name.rsplit('.',2)[0]
                source=runner.model.get_submodule(attention)
                require(block.self_attn is not source and source.v41_impl.role.is_index_source
                        and source.v41_impl.role.compress_ratio==2, 'TRACE_INDEX_SOURCE')
                for site,module in ((path+'.self_attn',block.self_attn),(attention,source)):
                    require(getattr(module,'packed_cache_ops',None) is None, 'TRACE_PACKED_MLA')
                    self.sites[id(module)]=site
                    self._bind(module.v41_impl, '_forward_attention', self.v41)
                self._bind(torch.ops._C_ascend, 'npu_sparse_flash_mla', self.mla)
        except Exception:
            self.detach()
            raise

    def status(self):
        return dict(calls=self.calls, dropped=self.dropped, failed=self.failed,
                    pending=self.frame is not None, sites=sorted(self.sites.values()), read_only=True)

    def reject(self,error):
        code=str(error)
        self.failed=self.failed or (code[:120] if code.startswith(('TRACE_','MASS_','QSA_','INDEX_'))
                                    else type(error).__name__)

    def begin(self,module,q,pos,**extra):
        require(self.frame is None and id(module) in self.sites and len(q)==len(pos),'TRACE_OVERLAP')
        self.frame=dict(site=self.sites[id(module)],q=q,pos=pos,targets=select_rows(pos),
                        rows=[],extra=extra)
        self.thread=threading.get_ident()

    def finish(self,out):
        f,self.frame=self.frame,None
        self.thread=None
        if not f or self.failed:
            return
        try:
            rows=f['rows']
            require([x['parent_row'] for x in rows]==f['targets'] and
                    all(x['raw']==_hash(out[x['parent_row']]) for x in rows),
                    'TRACE_PUBLICATION')
            if self.calls>=96:
                self.dropped+=1
                return
            info=dict(call=self.calls,rank=self.identity['rank'],boot=self.identity['boot'],
                      tp=self.identity['tp'],site=f['site'],first=f['pos'][0],last=f['pos'][-1],
                      length=len(f['pos']),rows=rows,qualified=False)
            with self.output.open('a',encoding='utf8') as handle:
                handle.write(json.dumps(info,allow_nan=False)+'\n')
            self.calls+=1
        except Exception as error:
            self.reject(error)

    def qsa(self,base,layer,query,kv_cache,attn_metadata,output,token_to_req,
            logical_positions,seq_lens):
        if not self.failed and self.marker.is_file():
            try:
                n=attn_metadata.num_actual_tokens
                require(integers(token_to_req[:n])==[0]*n,'TRACE_QSA_REQUEST')
                pos=integers(logical_positions[:n])
                require(pos and int(seq_lens[0])==pos[-1]+1,'TRACE_QSA_LENGTH')
                self.begin(layer,query[:n],pos,cache=kv_cache,published=output[:n],
                           table=integers(attn_metadata.block_table[0]))
            except Exception as error:
                self.reject(error)
        result=base(layer,query,kv_cache,attn_metadata,output,token_to_req,logical_positions,seq_lens)
        self.finish(result)
        return result

    def gbsa(self,base,q,key,value,indices,counts,blocks,**kw):
        result=base(q,key,value,indices,counts,blocks,**kw)
        f=self.frame
        if f is not None and self.thread==threading.get_ident() and not self.failed:
            try:
                extra=f['extra']
                same_views(extra['cache'],(key,value))
                start=query_start(f['q'],q,extra['published'],kw.get('out'))
                for i in f['targets']:
                    if start<=i<start+len(q):
                        r=qsa_record(q,key,value,indices,counts,blocks,kw,result[0],i-start,
                                     f['pos'][i],extra['table'])
                        f['rows'].append(dict(r,parent_row=i))
            except Exception as error:
                self.reject(error)
        return result

    def v41(self,base,attn,q,metadata,compressed_indices,**kw):
        if not self.failed and self.marker.is_file():
            try:
                swa=metadata.swa
                require(swa.num_reqs==1 and swa.num_actual_tokens==len(q),'TRACE_V41_REQUEST')
                self.begin(attn,q,integers(swa.positions[:len(q)]),swa=swa,attention=attn)
            except Exception as error:
                self.reject(error)
        result=base(attn,q,metadata,compressed_indices,**kw)
        self.finish(result)
        return result

    def mla(self,base,q,*args,**kw):
        result=base(q,*args,**kw)
        f=self.frame
        if f is not None and self.thread==threading.get_ident() and not self.failed:
            try:
                m=f['extra']['attention']
                swa=f['extra']['swa']
                replay=swa.replay_block_table is not None
                require(not args and same(f['q'],q) and same(m.attn_sink,kw['sinks']),
                        'TRACE_MLA_OPERAND')
                if replay:
                    require(same(kw['ori_block_table'],swa.replay_block_table) and
                            same(kw['seqused_ori_kv'],swa.replay_seq_lens),'TRACE_MLA_REPLAY')
                else:
                    require(same(kw['ori_kv'],m.dsa_attn.swa_cache_layer.kv_cache[0])
                            and same(kw['ori_block_table'],swa.block_table[:1]),'TRACE_MLA_PAGES')
                if kw['cmp_ratio']:
                    require(same(kw['cmp_kv'],m.long_kv_cache.kv_cache[0]),'TRACE_MLA_SOURCE')
                for i in f['targets']:
                    r=mla_record(q,kw,result[0],i,f['pos'][i],replay=replay)
                    f['rows'].append(dict(r,parent_row=i))
            except Exception as error:
                self.reject(error)
        return result
