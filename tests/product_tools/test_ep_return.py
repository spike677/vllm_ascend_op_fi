"""Independent finite-row validation and stale or incomplete reader counterexamples."""
from copy import deepcopy
from unittest import TestCase
import torch

from dcatpfi_tools.service_ep_observer import row_evidence, floating
from dcatpfi_tools.service_ep_gather_return import capture, check_returns
from ep_return import route
from ep_observation_review import one


def inputs():
    a = torch.ones((4,8), dtype=torch.bfloat16)
    a[2].view(torch.int16).fill_(0x7fc0)
    b = a.clone()
    b[2].view(torch.int16).fill_(0x7fff)
    hidden = torch.arange(4*2048, dtype=torch.bfloat16).reshape(4,2048)
    hidden[2] = float('nan')
    h = row_evidence(hidden,2048)
    # Simulated scatter math is out of scope. Its returned rows are a separate witness.
    local = (hidden[:2]+1).contiguous()
    events = [
        dict(call='token_dispatch',reference_rows=row_evidence(a,8),converted=floating(a)),
        dict(call='npu_moe_token_unpermute',received_rows=row_evidence(b,8),weights=floating(b),
             unpermuted=deepcopy(h)),
        dict(call='token_combine',combined=deepcopy(h)),
        dict(call='reduce_scatter',scatter_input=h,scatter_output=row_evidence(local,2048)),
        dict(call='finalize',returned=row_evidence(local[:1],2048))]
    return events,['valid','pad','dummy','pad'],1,2,1


class RowReturn(TestCase):
    def test_reference_scope(self):
        d = route(*inputs())
        self.assertEqual(d['counts']['dummy_nan_mismatch'],1)
        self.assertEqual(d['counts']['valid_exact'],1)
        self.assertEqual(d['counts']['valid_returned'],1)
        self.assertEqual(d['counts']['dummy_combine_nonfinite'],2048)
        self.assertEqual((d['expected_nan'],d['actual_nan']),(['7fc0'],['7fff']))

    def test_extra_finite_change_is_not_hidden(self):
        for row in (0,1):
            args = inputs()
            item = one(args[0],'npu_moe_token_unpermute')['received_rows']
            item['digests'][row] = 'f'*64
            with self.assertRaisesRegex(ValueError,'EP_ROW_PROBS_CHANGE'):
                route(*args)

    def test_bad_or_unrelated_payload(self):
        for code, reason in [('7f80','EP_NAN_ENCODING'),('7fc0','EP_NAN_ROW_BITS')]:
            args = inputs()
            one(args[0],'npu_moe_token_unpermute')['received_rows']['nan_bits'] = [code]
            with self.assertRaisesRegex(ValueError,reason):
                route(*args)

    def test_detect_changed_or_missing_row(self):
        for code, stage, key in [('EP_COMBINE_READER','token_combine','combined'),
                                 ('EP_RETURN_CROP','finalize','returned'),
                                 ('EP_RETURN_CROP','reduce_scatter','scatter_output')]:
            args = inputs()
            item = one(args[0],stage)[key]
            item['digests'][0] = 'f'*64
            with self.assertRaisesRegex(ValueError,code):
                route(*args)
        args = inputs()
        args[1][2] = 'valid'
        with self.assertRaisesRegex(ValueError,'EP_BUSINESS_FINITE'):
            route(*args)


class PaddedReturn(TestCase):
    tp=((6,2),(3,8))

    def receipts(self,valid,physical,early=True):
        rows=[]
        sends=[]
        for engine,team in enumerate(self.tp):
            count=0 if engine else valid
            source=list(range(count))+[None]*(physical-count)
            part=torch.ones((physical,2),dtype=torch.bfloat16)
            part[count:]=float('nan')
            sends.append(capture(part))
            recv=part+part
            pad=(-physical)%len(team)
            joined=torch.full((physical+pad,2),3,dtype=torch.bfloat16)
            shared=joined[:physical]
            parts=[capture(p) for p in joined.chunk(len(team))]
            for j,rank in enumerate(team):
                send=recv if early else shared+recv
                total=send+send
                tail=dict(members=list(team),mode='routed_first_add' if early else 'add',
                          routed=capture(recv),shared=capture(shared),send=capture(send),
                          receive=capture(total),consumer=capture(total))
                row=dict(rank=rank,column=[t[j] for t in self.tp],source=list(source),extent=physical,
                         dp_receive=capture(recv),dp_crop=capture(recv),local_crop_read=capture(recv),
                         tp_tail=tail)
                if early:
                    tail.update(joined=capture(shared+total),next_read=capture(shared+total))
                    row.update(shared_dp=dict(metadata=[physical,pad],send=parts[j],parts=parts,
                                               crop=capture(shared)),
                               routed_pre_sum=capture(recv),final=tail['routed']['sha256'],
                               local_reader=tail['routed']['sha256'])
                rows.append(row)
        for row in rows:
            row['dp_send']=deepcopy(sends)
        return rows

    def test_physical_crop_and_only_real_sum_words(self):
        # Both runner padding and an odd-sized unpadded runner occur. Dummy
        # and pad lanes can be nonfinite and must contribute no business words.
        for valid,physical in ((1,2),(3,4),(5,6),(31,32),(3,3)):
            for early in (False,True):
                with self.subTest(valid=valid,early=early):
                    proof=check_returns(self.tp,self.receipts(valid,physical,early))
                    self.assertEqual((proof['dp_sum_words'],proof['tp_sum_words'],
                                      proof['shared_add_words']),(4*valid,2*valid,4*valid))
                    if early:
                        self.assertEqual(proof['shared_rows_by_tp'],[[(valid+1)//2,valid//2],[0,0]])

    def test_physical_readers_and_prefix_still_required(self):
        for reason in ('EP_SHARED_DP_PREFIX','EP_SHARED_DP_RETURN','EP_TP_RETURN','EP_SUM_VALUE'):
            rows=self.receipts(3,4)
            first=rows[0]
            if reason=='EP_SHARED_DP_PREFIX':
                first['source']=[0,None,1,None]
            elif reason=='EP_SHARED_DP_RETURN':
                first['shared_dp']['metadata']=[3,1]
            elif reason=='EP_TP_RETURN':
                first['tp_tail']['consumer']['words'][-1]=0
            else:
                first['dp_send'][0]['words'][0]=0
            with self.subTest(reason=reason),self.assertRaisesRegex(ValueError,reason):
                check_returns(self.tp,rows)
