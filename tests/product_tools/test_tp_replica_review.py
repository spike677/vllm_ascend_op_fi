"""Per-engine CPU receipts. Deliberately use unequal local schedules."""
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
from unittest import IsolatedAsyncioTestCase, TestCase

import torch

from dcatpfi_tools.service_replicas import merge_views
from fault_injection.b3.service_catalogue import CONTRACTS, TP_NAME
from fault_injection.b3.service_tp_operand import prepare, ballot, agree
from fault_injection.b3.service_tp_trace import sample
from tools.service_validation.tp_replica_review import exact_column, review_queries, step_result
import test_tp_replica as census_test


def senders(width, engine):
    features = 2048 if width == 2 else 5120
    src = torch.zeros((width,1,features),dtype=torch.bfloat16)
    for i in range(width):
        src[i,0,i*(features-1)//63] = 127*2**i
        src[i,0,-1] = (1+engine)*2**i
        src[i,0,1] = 1.5*2**i
    items = [prepare(x,1,features) for x in src]
    out = torch.stack([x.tensor.float() for x in items]).sum(0).bfloat16()
    rows = []
    for item in items:
        send = dict(sample(item.tensor),stream=2)
        recv = dict(sample(out),stream=2,ptr=send["ptr"])
        reader = send["ptr"] if width==2 else out.data_ptr()
        rows.append(dict(request=str(engine)*64, members=1, rows=1, step=1, send=send, received=recv,
                         source_unchanged=True, source=item.original_sha256, changed=item.changed,
                         scale_bits=item.step_fp32, reader=reader, published=reader, linear=send["ptr"]))
    return rows


def status(census, identity, lengths):
    run = census["run"]
    spec = CONTRACTS[TP_NAME]
    inv = census["tp_inventory"]
    key = [run, "cpu-control", 4, TP_NAME]
    active = dict(key=key,owner=key[1],name=key[3],site=inv["site"])
    ranks = []
    for e,n in enumerate(lengths):
        group = census["tp"][e]
        for ordinal, row in enumerate(senders(len(group), e)):
            events = [dict(row,step=i+1) for i in range(n)]
            report = dict(group=group,group_name=inv["engines"][e]["group_name"], rank_index=ordinal,
                          monitor_active=True,role=spec.role.key,reader=spec.role.reader(census["profile"]),
                          mode=spec.mode,gain=spec.gain,native_proven=False,first_failure=None,
                          attempts=dict(failed=0,hits=n,consumed=n),missing=0,refusals=0,sums=n,
                          unchanged_sources=n,readers=n,steps=n,changed_elements=row["changed"]*n,
                          membership_sha256=sha256((row["request"]*n).encode()).hexdigest(),
                          digest=sha256((row["received"]["sha256"]*n).encode()).hexdigest(),receipts=events)
            ranks.append(dict(rank=group[ordinal],ok=True,value=dict(owner=key[1],report=report)))
    return dict(active_key=active, exit_code=0, inflight=0, service=run, identity=identity,ranks=ranks)


class Numerical(TestCase):
    def test_tree_dependence(self):
        values = [256., 1., -256.] + [0.]*5
        self.assertIsNone(exact_column(values))
        outcomes = set()
        for order in permutations(values[:3]):
            x,y,z = torch.tensor(order,dtype=torch.bfloat16)
            outcomes.add(float(x+y+z))
        self.assertEqual(outcomes, {0.,1.})
        self.assertEqual(exact_column([2.**i for i in range(8)]), 255)
        self.assertIsNone(exact_column([2.**-128]+[0.]*7))

    def test_all_eight_senders(self):
        events = senders(8,0)
        step = step_result(events,"v41",1)
        self.assertEqual(step["exact_columns"],64)
        for ev in events:
            ev["received"]["words"][-1] = ev["received"]["words"][0]
        with self.assertRaisesRegex(ValueError, "ORDER_INDEPENDENT"):
            step_result(events,"v41",1)

    def test_ballot_is_per_group_and_per_step(self):
        groups = [tuple(range(i,16,2)) for i in (0,1)]
        shape=(1,5120)
        for e,g in enumerate(groups):
            def votes(group, step, refused=None):
                return [ballot(group,r,"key",step,shape,r!=refused) for r in group]
            self.assertTrue(agree(g,"key",e+1,shape,votes(g,e+1)))
            self.assertFalse(agree(g,"key",e+1,shape,votes(g,e+1,g[-1])))
            for replies in [votes(groups[1-e],e+1),votes(g,e+2),votes(g,e+1)[:-1],
                            votes(g,e+1)[::-1]]:
                with self.assertRaises((ValueError,RuntimeError)):
                    agree(g,"key",e+1,shape,replies)


class PerEngine(IsolatedAsyncioTestCase):
    async def test_idle_and_uneven_steps(self):
        for width in (2,8):
            view = await census_test.OrderedPair.collect(self,width)
            census = merge_views([view])
            ids = view["identity"]
            query = status(census,ids,(2,0))
            key = query["active_key"]["key"]
            result = review_queries(census,ids,key,[query])
            self.assertEqual([r["observed"] for r in result["groups"]],[True,False])
            second = deepcopy(query)
            fresh = status(census,ids,(2,1))
            second["ranks"][width:] = fresh["ranks"][width:]
            result = review_queries(census,ids,key,[query,second])
            self.assertEqual([r["exact_columns"] for r in result["groups"]],[128,64])
            self.assertFalse(result["qualification_granted"])
            for change in ("missing","group","worker","stale","retired","clock","history","owner"):
                bad=deepcopy(second)
                last=bad["ranks"][-1]
                if change=="missing":
                    bad["ranks"].pop()
                elif change=="group":
                    last["value"]["report"]["group"]=census["tp"][0]
                elif change=="worker":
                    bad["identity"][-1]["boot"]="stale"
                elif change=="stale":
                    bad["active_key"]["key"][2]=5
                elif change=="retired":
                    last["value"]["report"]["monitor_active"]=False
                elif change=="clock":
                    last["value"]["report"]=query["ranks"][-1]["value"]["report"]
                elif change=="history":
                    bad["ranks"][0]["value"]["report"]["receipts"][0]["linear"]=12
                else:
                    last["value"]["owner"]="someone else"
                with self.assertRaises(ValueError,msg=change):
                    review_queries(census,ids,key,[query,bad])
