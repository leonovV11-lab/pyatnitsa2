"""An offline 100-member forecast and objection arena. No APIs or order execution."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import isfinite
from multiprocessing import get_context
from statistics import median

from paper_evidence_review import assess

METHODS = ("unconditional", "trend_analogs", "reversal_analogs", "volatility_analogs", "joint_analogs")
AGENTS = tuple((method, n) for method in METHODS for n in range(24, 64, 2))
MIN_TRIALS = 12
P = (0.1, 0.5, 0.9)


@dataclass(frozen=True)
class Snapshot:
    asset: str
    closes: tuple
    # Feed checks carry their own observed_at and known_at times.
    as_of: float
    evidence: tuple
    roundtrip_cost_pct: float
    horizon_bars: int = 8
    asset_kind: str = "crypto"


def quantiles(values):
    seq = sorted(values)
    result = []
    for p in P:
        x = p*(len(seq)-1)
        lo = int(x)
        frac = x-lo
        result.append(seq[lo]*(1-frac)+seq[min(lo+1,len(seq)-1)]*frac)
    return tuple(result)


def features(prices, index):
    m = prices[index]/prices[index-4]-1
    v = max(prices[index-4:index+1])/min(prices[index-4:index+1])-1
    return (m,v)


def predict(prices, method, size, horizon, cut):
    # Non-overlapping outcome windows; their ends are at or before cut.
    indexes = list(range(cut-horizon, 3, -horizon))[:max(128,size*3)]
    if len(indexes)<16:
        return None
    m,v=features(prices,cut)
    if method=="unconditional":
        pick=indexes[:size]
    else:
        def distance(idx):
            x,y=features(prices,idx)
            if method=="trend_analogs":
                return abs(x-m)
            if method=="reversal_analogs":
                return abs(x+m)
            if method=="volatility_analogs":
                return abs(y-v)
            return abs(x-m)+abs(y-v)
        pick=sorted(indexes,key=lambda i:(distance(i),-i))[:size]
    return quantiles([100*(prices[i+horizon]/prices[i]-1) for i in pick])


def loss(q, actual):
    return sum(max(p*(actual-x),(p-1)*(actual-x)) for p,x in zip(P,q))/len(P)


def forecast_job(prices, method, size, horizon):
    end=len(prices)-1
    out=predict(prices,method,size,horizon,end)
    if out is None:
        return None
    score=[]; baseline=[]; coverage=0
    # Evaluate at most 32 historical, non-overlapping forecasts. At each
    # decision point both forecasts can see only prices available by then.
    for cut in range(end-32*horizon,end,horizon):
        if cut<17*horizon+4:
            continue
        estimate=predict(prices,method,size,horizon,cut)
        ref=predict(prices,"unconditional",32,horizon,cut)
        if estimate is None or ref is None:
            continue
        actual=100*(prices[cut+horizon]/prices[cut]-1)
        score.append(loss(estimate,actual)); baseline.append(loss(ref,actual))
        coverage += estimate[0]<=actual<=estimate[2]
    n=len(score)
    return {"agent":f"{method}:{size}","family":method,"forecast":out,"trials":n,
            "loss":sum(score)/n if n else None,
            "baseline_loss":sum(baseline)/n if n else None,
            "coverage":coverage/n if n else None}


def debate(reports, cost):
    audit=[]; valid=[]
    for r in reports:
        if r is None:
            continue
        why=[]
        if r["trials"]<MIN_TRIALS:
            why.append("insufficient_completed_trials")
        elif r["loss"]>=r["baseline_loss"]:
            why.append("not_better_than_reference")
        if why:
            audit.append({"round":1,"against":r["agent"],"objections":why})
        else:
            valid.append(r)
    valid.sort(key=lambda r:(r["loss"],r["agent"]))
    # Keep alternative methods rather than ten parameter copies of one method.
    shortlisted=[]; per_family={}
    for r in valid:
        count=per_family.get(r["family"],0)
        if count>=2:
            audit.append({"round":1,"against":r["agent"],"objections":["family_cap"]})
        else:
            shortlisted.append(r); per_family[r["family"]]=count+1
    for target in shortlisted:
        others=[r for r in shortlisted if r["family"]!=target["family"]]
        opposing=[r for r in others if r["forecast"][1]*target["forecast"][1]<0]
        if opposing:
            audit.append({"round":2,"by":opposing[0]["agent"],"against":target["agent"],
                          "objections":["opposite_median"],"effect":"disagreement_not_disqualification"})
        if target["forecast"][1]<=cost:
            audit.append({"round":2,"by":"cost_referee","against":target["agent"],
                          "objections":["median_move_does_not_cover_round_trip"],
                          "effect":"retained_as_counterevidence"})
    return shortlisted,audit


def run_arena(snapshots, max_workers=4, *, spawn=False):
    """Enqueue 100 jobs for every provided asset in one bounded process pool."""
    if max_workers<1 or max_workers>32:
        raise ValueError("Invalid worker count")
    items=list(snapshots)
    if len({s.asset for s in items})!=len(items):
        raise ValueError("One snapshot per asset")
    gates={}
    for s in items:
        if (not s.asset or not isinstance(s.horizon_bars,int) or s.horizon_bars<1
                or not isfinite(s.roundtrip_cost_pct) or s.roundtrip_cost_pct<0
                or any(not isfinite(p) or p<=0 for p in s.closes)):
            raise ValueError("Invalid snapshot")
        gates[s.asset]=assess(s.evidence,as_of=s.as_of,asset_kind=s.asset_kind)
    out={}
    if not items:
        return out
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=get_context("spawn") if spawn else None) as pool:
        jobs={s.asset:[pool.submit(forecast_job,s.closes,method,size,s.horizon_bars)
                       for method,size in AGENTS] for s in items}
        for s in items:
            reports=[job.result() for job in jobs[s.asset]]
            final,audit=debate(reports,s.roundtrip_cost_pct)
            vector=tuple(median(r["forecast"][i] for r in final) for i in range(3)) if final else None
            reason=[]
            if gates[s.asset]["result"]!="paper_candidate_not_prediction":
                reason.append(gates[s.asset]["result"])
            if len({r["family"] for r in final})<2:
                reason.append("too_few_model_families")
            # Dissent cannot be removed by majority vote. No claim of
            # ensemble calibration from these descriptive percentile medians.
            if final and any(r["forecast"][1]<=0 for r in final):
                reason.append("finalists_include_nonpositive_median")
            if vector is None or vector[0]-s.roundtrip_cost_pct<=0:
                reason.append("low_scenario_does_not_clear_cost")
            out[s.asset]={"mode":"offline_paper","status":"watch_only" if reason else "paper_candidate",
                          "cast":len(jobs[s.asset]),"finished_forecasts":sum(x is not None for x in reports),
                          "horizon_bars":s.horizon_bars,"roundtrip_cost_pct":s.roundtrip_cost_pct,
                          "descriptive_scenarios_gross_pct":vector,
                          "descriptive_scenarios_net_long_pct":
                              tuple(v-s.roundtrip_cost_pct for v in vector) if vector else None,
                          "checks":gates[s.asset],"skip_reasons":reason,"forecasts":reports,
                          "finalists":final,"objections":audit}
    return out



def main():
    """Run on a prepared offline snapshot or on explicitly synthetic prices."""
    import argparse
    import json
    from math import cos, sin
    from pathlib import Path
    from paper_evidence_review import Evidence

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Local JSON containing an array of snapshots")
    source.add_argument("--demo", action="store_true", help="Use only invented prices and evidence")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.demo:
        now = 10_000.0
        closes = tuple(100+i*.013+2*sin(i/9)+.4*cos(i/17) for i in range(600))
        inputs = [Snapshot("DEMO-A", closes, now, (), .35),
                  Snapshot("DEMO-B", closes, now,
                           (Evidence("news","block","issuer:demo",now,now,True),), .35)]
    else:
        try:
            rows = json.loads(args.input.read_text(encoding="utf-8"))
            inputs = [Snapshot(
                asset=row["asset"], closes=tuple(row["closes"]), as_of=row["as_of"],
                evidence=tuple(Evidence(**e) for e in row.get("evidence", ())),
                roundtrip_cost_pct=row["roundtrip_cost_pct"], horizon_bars=row.get("horizon_bars",8),
                asset_kind=row.get("asset_kind","crypto"),
            ) for row in rows]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
    print(json.dumps(run_arena(inputs,max_workers=args.workers),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
