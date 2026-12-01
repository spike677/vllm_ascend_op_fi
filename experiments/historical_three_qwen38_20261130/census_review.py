"""Review observed natural chains; never infer qualification from a site name."""
import hashlib,json,pathlib,sys
from gates import eligible_alias

def review(report):
    result={"status":"CENSUS_INCOMPLETE","selected_site":None,"sites":{},"issues":[]}
    rounds=report.get("alias_census",[])
    if len(rounds)!=2 or report.get("alias_census_transparent") is not True:
        result["issues"].append("TWO_TRANSPARENT_ROUNDS_REQUIRED");return result
    for round_index,round_ in enumerate(rounds):
        ranks=round_.get("ranks",[])
        if sorted(r.get("rank") for r in ranks)!=[0,1]:
            result["issues"].append("TWO_RANKS_REQUIRED");continue
        for rank in ranks:
            result.setdefault("coverage",[]).append({"round":round_index,"rank":rank["rank"],
                "aten_view_writes":len(rank.get("aten_view_writes",[])),
                "opaque_custom_schemas":rank.get("opaque_custom_schemas"),"truncated":rank.get("truncated")})
            for event in rank.get("events",[]):
                site=event["site"];record=result["sites"].setdefault(site,{"counts":{},"valid":True})
                key=f"round{round_index}.rank{rank['rank']}";record["counts"][key]=record["counts"].get(key,0)+1
                checks=[event.get(k) is True for k in ("shared_storage","target_is_view","returned_view_same_storage",
                    "direct_consumer_same_storage","projection_reads_exact_produced_value","device_consumer_completed","gate_device_read_completed")]
                checks += [event.get("injection_enabled") is False,event.get("format")==2,
                    event.get("gate_input_sha256")==event.get("after_sha256"),
                    event.get("base_offset")==event.get("view_offset"),event.get("base_is_view_object") is False]
                record["valid"] &= all(checks)
    for site,record in result["sites"].items():
        counts=record["counts"]
        record["qualified"]=(record["valid"] and len(counts)==4 and len(set(counts.values()))==1 and min(counts.values())>=2)
    selected=[site for site,r in result["sites"].items() if r["qualified"] and ".layers.31." in site]
    if len(selected)==1 and not result["issues"]:
        result.update(status="QUALIFIED",selected_site=selected[0],fidelity="ND view lost-update semantics; not historical NZ reproduction",
            safe_health_boundary="Ephemeral Attention output; hold original and detached storage until real gate and projection device reads complete. No persistent cache writes redirected.")
    return result

if __name__=="__main__":
    path=pathlib.Path(sys.argv[1]);raw=path.read_bytes();out=review(json.loads(raw));out["source_receipt_sha256"]=hashlib.sha256(raw).hexdigest()
    print(json.dumps(out,indent=2))
