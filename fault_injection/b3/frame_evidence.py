"""Bounded scheduler evidence, collected only while measurement is enabled.

Counter tensors stay on device until the explicit page read. An incomplete or
truncated log cannot prove concurrent coverage.
"""
class FrameEvidence:
    def __init__(self,capacity=256):
        if type(capacity) is not int or not 1<=capacity<=8192:raise ValueError('B3_FRAME_CAPACITY')
        self.capacity=capacity;self.rows=[];self.dropped=0;self.pending_sample=None

    def expect_sample(self,record):
        if self.pending_sample is not None:raise ValueError('B3_FRAME_PREVIOUS_SAMPLE_INCOMPLETE')
        if not self.rows or self.rows[-1] is not record:raise ValueError('B3_SAMPLE_FRAME_NOT_CURRENT')
        self.pending_sample=record

    def finish_sample(self,*,rank,sequence,owner,generation,counts_before,counts,failure):
        record=self.pending_sample
        if record is None:return
        if any(record[k]!=v for k,v in dict(rank=rank,sequence=sequence,owner=owner,generation=generation).items()):
            raise ValueError('B3_SAMPLE_FRAME_IDENTITY_CHANGED')
        record['delta']+=counts-counts_before
        record['failure']=record['failure'] or failure
        record['consumer_boundary']='sample_tokens'
        self.pending_sample=None

    def begin(self,*,rank,sequence,owner,generation,recipe_sha256,scheduled,counts,skipped):
        if not scheduled or any(not isinstance(k,str) or not k or type(v) is not int or v<1 for k,v in scheduled.items()):
            raise ValueError('B3_FRAME_SCHEDULER_IDENTITY')
        return dict(rank=rank,sequence=sequence,owner=owner,generation=generation,recipe_sha256=recipe_sha256,
                    scheduled=dict(scheduled),before=counts.clone(),skipped_before=skipped)

    def finish(self,record,counts,skipped,*,failure):
        record['delta']=counts-record.pop('before')
        record['skipped_batch_frames']=skipped-record.pop('skipped_before')
        record['failure']=failure
        if len(self.rows)==self.capacity:self.rows.pop(0);self.dropped+=1
        self.rows.append(record)

    def page(self,cursor=0,limit=32):
        if type(cursor) is not int or not 0<=cursor<=len(self.rows) or type(limit) is not int or not 1<=limit<=32:
            raise ValueError('B3_FRAME_CURSOR')
        stop=min(cursor+limit,len(self.rows))
        rows=[dict(**{k:v for k,v in row.items() if k!='delta'},target_count_delta=row['delta'].cpu().tolist())
              for row in self.rows[cursor:stop]]
        return dict(frames=rows,next_cursor=stop if stop<len(self.rows) else None,boundary='execute_model',
                    dropped=self.dropped,complete=self.dropped==0 and self.pending_sample is None,count_columns=['applied','consumed','failed'])
