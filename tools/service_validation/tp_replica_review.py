"""Offline review of query evidence for two independent TP SUM groups.

Do not infer a reduction tree for TP8 or turn missing traffic into a hit.
No recovery, native-symbol or deployment status is granted by this check.
"""
from hashlib import sha256
from math import isfinite

from fault_injection.b3.service_catalogue import CONTRACTS, TP_NAME
from .tp_entry_review import check, checked_operands, replay
from .tp_reference import as_float, step_value


def exact_column(values):
    """Sufficient condition for exact addition in any binary BF16 or wider tree.

    Express all senders on the finest required binary lattice. If every subset
    is at most 256 lattice units in magnitude, every intermediate fits BF16's
    eight significant bits. Exclude subnormal units and overflow. No claim is
    made for columns outside this conservative subset.
    """
    check(len(values) == 8 and all(isfinite(v) for v in values), "COLUMN")
    parts = [v.as_integer_ratio() for v in values if v]
    if not parts:
        return 0.0
    denom = max(d for _, d in parts)
    scaled = [n*(denom//d) for n,d in parts]
    quantum = min(abs(n) & -abs(n) for n in scaled)
    positive = sum(n for n in scaled if n > 0)
    negative = -sum(n for n in scaled if n < 0)
    peak = max(positive, negative)
    if peak > 256*quantum or quantum/denom < 2.0**-126 or peak/denom > as_float(0x7f7f):
        return None
    return (positive-negative)/denom


def step_result(rows, model, step):
    for r in rows:
        step_value(r["scale_bits"])
    if model == "q4":
        result = replay(rows, True, step)
        return dict(step=step, exact_columns=result["sampled"], unresolved_columns=0,
                    received=result["received"])
    check(model == "v41", "PROFILE")
    send, received = checked_operands(rows, False, step, 8)
    exact = 0
    for values, actual in zip(zip(*(x.tolist() for x in send), strict=True),
                              received[0].tolist(), strict=True):
        value = exact_column(values)
        if value is not None:
            check(actual == value, "ORDER_INDEPENDENT_SUM")
            exact += 1
    return dict(step=step, exact_columns=exact, unresolved_columns=64-exact,
                received=rows[0]["received"]["sha256"])


def trace(report, group, ordinal, name, model, *, paired=False):
    spec = CONTRACTS[TP_NAME]
    events = report["receipts"]
    check(report["group"] == group and all(type(r) is int for r in report["group"])
          and report["group_name"] == name and type(report["rank_index"]) is int
          and report["rank_index"] == ordinal and report["monitor_active"] is True
          and report["role"] == spec.role.key and report["reader"] == spec.role.reader(model)
          and report["mode"] == spec.mode and report["gain"] == spec.gain
          and report["native_proven"] is False, "LOCAL_TP_BINDING")
    attempts = report["attempts"]
    # Paired SumLayers emits an explicit omission count per site. Earlier
    # query protocols still have to supply their entire operand trace.
    omitted = report.get("detail_omitted", 0) if paired else 0
    hits = sum((x["source_sample"]["valid_changed"] if paired else x["changed"])>0 for x in events)
    changes = sum(x["changed"] for x in events)
    check(type(omitted) is int and omitted >= 0
          and (not paired or len(events)==min(32,report["steps"]))
          and report["first_failure"] is None and attempts["failed"] == 0
          and report["missing"] == report["refusals"] == 0
          and all(type(n) is int for n in (attempts["consumed"], attempts["hits"], report["sums"],
                  report["unchanged_sources"],report["readers"],report["steps"],report["changed_elements"]))
          and attempts["consumed"] == report["sums"] == report["unchanged_sources"]
          == report["readers"] == report["steps"] == len(events)+omitted
          and 0 <= attempts["hits"]-hits <= omitted
          and report["changed_elements"]-changes >= attempts["hits"]-hits
          and (omitted or report["changed_elements"] == changes), "LOCAL_TP_STEPS")
    if not omitted:
        check(report["membership_sha256"] == sha256("".join(x["request"] for x in events).encode()).hexdigest()
              and report["digest"] == sha256("".join(x["received"]["sha256"] for x in events).encode()).hexdigest(),
              "LOCAL_TP_TRACE")
    return events


def review_queries(census, initial, key, queries):
    """Consume complete post-wave query snapshots, independently per engine."""
    from dcatpfi_tools.service_replicas import verify_identity
    inv = census["tp_inventory"]
    model = census["profile"]
    check(inv["candidate_only"] is True and not inv["rejected"] and census["apis"] == [0]
          and census["api_count"] == 1 and census["lb"] == "internal" and queries
          and len(key) == 4 and key[0] == census["run"] and type(key[1]) is str and key[1]
          and type(key[2]) is int and key[2] > 0 and key[3] == TP_NAME, "SCOPE")
    groups = census["tp"]
    order = groups[0] + groups[1]
    width = {"q4":2,"v41":8}[model]
    check(len(order) == len(set(order)) == 2*width and [x["rank"] for x in initial] == order
          and set(census["ep"]) == set(order) and len(census["ep"]) == len(order)
          and set(census["boots"]) == set(order) and len(set(census["boots"].values())) == len(order)
          and len(inv["engines"]) == 2, "CENSUS")
    registry = {e:[dict(identity=x, rank=x["rank"], boot=x["boot"])
                   for x in initial[e*width:(e+1)*width]] for e in (0,1)}
    check(verify_identity(census, registry, initial[0]["software"]["sha256"]) == groups, "ROSTER")
    for e, group in enumerate((groups[0], groups[1])):
        rec = inv["engines"][e]
        check(len(group) == width and rec["members"] == group and rec["engine"] == e, "GROUPS")
        for x in initial[e*width:(e+1)*width]:
            r = x["rank"]
            check(x["boot"] == census["boots"][r] and x["tp"] == group
                  and x["ep"] == census["ep"] and x["replica"]["engine"] == e
                  and x["replica"]["run"] == key[0] and x["profile"] == model, "IDENTITY")
    prior = {r:[] for r in order}
    for query in queries:
        active = query["active_key"]
        check(query["service"] == key[0] and active["key"] == list(key) and active["owner"] == key[1]
              and active["name"] == key[3] and active["site"] == inv["site"]
              and query["exit_code"] == 0 and query["inflight"] == 0 and query["identity"] == initial
              and [r["rank"] for r in query["ranks"]] == order, "QUERY_SCOPE")
        for i, row in enumerate(query["ranks"]):
            e, ordinal = divmod(i, width)
            rank, value = row["rank"], row["value"]
            check(row["ok"] is True and type(rank) is int and value["owner"] == key[1], "QUERY_OWNER")
            current = trace(value["report"], groups[e], ordinal, inv["engines"][e]["group_name"], model)
            check(current[:len(prior[rank])] == prior[rank], "HISTORY")
            prior[rank] = current
        for group in groups.values():
            check(len({len(prior[r]) for r in group}) == 1, "STEP_GAP")
    result = []
    for e in (0,1):
        ranks = groups[e]
        steps = [step_result(rows, model, i)
                 for i,rows in enumerate(zip(*(prior[r] for r in ranks), strict=True),1)]
        result.append(dict(engine=e, members=ranks, steps=steps, observed=bool(steps),
                           exact_columns=sum(x["exact_columns"] for x in steps),
                           unresolved_columns=sum(x["unresolved_columns"] for x in steps)))
    return dict(groups=result, generation=key[2], actual_symbol_proven=False, qualification_granted=False)
