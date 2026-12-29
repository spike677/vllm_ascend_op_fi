"""Witness the owned alias wrapper's actual private write without changing it."""
from .attention_alias_witness import PrivateWriteWitness,bytes_sha
from .contract_observer import request_rows
from .foundation_binding import require


class AliasProfile:
    def __init__(self,observer,runtime,wrappers):
        self.o=observer;self.runtime=runtime;self.codes={};self.pending={};self.completed={}
        for site,obj,fn in wrappers:
            defaults=getattr(fn,'__kwdefaults__',{}) or {}
            require(obj.forward is fn and defaults.get('_site')==site and '_signature' in defaults
                and any(o is obj and n=='forward' and f is fn for o,n,f in runtime.permanent_bindings),
                'ALIAS_OBSERVER_OWNED_WRAPPER_REQUIRED')
            rows=self.codes.setdefault(fn.__code__,{})
            require(site not in rows,'ALIAS_OBSERVER_DUPLICATE_SITE')
            rows[site]=(obj,fn,defaults['_signature'])

    def profile(self,frame,event,arg):
        rows=self.codes.get(frame.f_code)
        if rows is None or event not in ('call','return'):return
        values=frame.f_locals;site=values.get('_site');entry=rows.get(site)
        if entry is None or values.get('runtime') is not self.runtime:return
        r=self.runtime;o=self.o
        if event=='call':
            if r.owner is None or r.recipe['handler']!='alias':return
            try:
                require(entry[0].forward is entry[1] and o.local.depth>0,'ALIAS_OBSERVER_WRAPPER_CHANGED')
                bound=entry[2].bind(*values['args'],**values['kwargs']);view=bound.arguments['output']
                witness=PrivateWriteWitness(r.alias_context,view,site);call=o.next_id()
                start=len(o.events);self.pending[id(frame)]=(witness,call,start)
                o.append(dict(kind='alias_writer_begin',frame=o.local.frame,site=site,call=call,
                    rows=request_rows(o.runner),boundary='writer',inputs={'output':o.values(view)},
                    view=o.values(view),base=o.values(witness.base),base_sha256=witness.before))
            except Exception as error:o.capture_error('ALIAS_WRITER_OBSERVATION:'+str(error))
        elif id(frame) in self.pending:
            witness,call,start=self.pending.pop(id(frame))
            try:
                calls=[e for e in o.events[start:] if e['kind']=='attention_begin'
                    and e['boundary']=='writer' and e['site']==site and e['frame']==o.local.frame]
                proof=witness.finish(r.alias_context,arg,real_writer_calls=len(calls))
                key=(site,o.local.frame);require(key not in self.completed,'ALIAS_DUPLICATE_MODULE_RETURN')
                self.completed[key]=(witness,call)
                o.append(dict(kind='alias_writer_end',frame=o.local.frame,site=site,call=call,
                    outputs=o.values(arg),base=o.values(witness.base),proof=proof,writer_call=calls[0]['call']))
            except Exception as error:o.capture_error('ALIAS_WRITER_OBSERVATION:'+str(error))

    def module_return(self,site,output):
        o=self.o;key=(site,o.local.frame)
        if key not in self.completed:return
        witness,call=self.completed.pop(key)
        try:
            require(output.untyped_storage().data_ptr()==witness.base.untyped_storage().data_ptr()
                and output.storage_offset()==0 and output.numel()==witness.base.numel(), 'ALIAS_MODULE_RETURN_BASE')
            final=bytes_sha(output);require(final==witness.before,'ALIAS_MODULE_RETURN_CHANGED')
            o.append(dict(kind='alias_module_return',site=site,frame=o.local.frame,call=call,
                outputs=o.values(output),base_sha256=final,base_unchanged=True))
        except Exception as error:o.capture_error('ALIAS_MODULE_OBSERVATION:'+str(error))

    def close(self):
        if self.pending:self.o.capture_error('ALIAS_WRITER_RETURN_MISSING')
        self.pending.clear()
        if self.completed:self.o.capture_error('ALIAS_MODULE_RETURN_MISSING')
        self.completed.clear()
