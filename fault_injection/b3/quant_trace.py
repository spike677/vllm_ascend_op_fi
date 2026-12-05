"""Acceptance records for private operands consumed by one actual QMM."""
def prepare(runtime,site,regions):
    trace=runtime.acceptance_trace;events=[]
    for label,original,replacement,oracle in regions:
        event=trace.begin(site=site+'/'+label,frame=runtime.sequence,request_ids=runtime.request_ids,eligible=True)
        events.append((event,original))
        try:trace.prepare(event,original,replacement,oracle)
        except ValueError:
            for known,_ in events:trace.fail(known,'B3_QMM_REFERENCE_PREPARATION_FAILED')
            raise
    for event,_ in events:trace.applied(event)
    return events


def consumed(runtime,events,reader):
    for event,original in events:
        runtime.acceptance_trace.consumed(event,reader)
        runtime.acceptance_trace.restored(event,original,boundary='ORIGINAL_QMM_OPERAND_UNMODIFIED')
