"""Collect company actions for the investable part of the recent listing archive."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .stability_broad_cash import KEYWORDS, extract
from .stability_broad_data import MIN_NOTIONAL, official_notices
from .stability_broad_v7 import inputs
from .stability_broad_validation_actions import split_record
from .stability_new_listings_data import OUT, stage_prices
from .stability_v2_data import SPAN, distribution


HISTORY = 63


def collect(stage):
    if stage=="validation":
        from .stability_new_listings_v12 import read_lock

        assemble(stage,read_lock()["new_codes"])
    else:
        assemble(stage,[])


def assemble(stage,codes):
    if stage=="validation":
        baseline,_ = inputs("validation")
        raw = stage_prices(stage,codes,baseline.index.strftime("%Y-%m-%d"))
    else:
        baseline,_ = inputs("train")
        raw = pd.read_csv(OUT/"train_new_quotes.csv",dtype={"date":str})
        amount = raw.assign(amount=raw.close*raw.volume).pivot(index="date",columns="code",values="amount")
        amount = amount.reindex(baseline.index.strftime("%Y-%m-%d"))
        eligible = (amount.rolling(20,min_periods=18).median().ge(MIN_NOTIONAL) &
                    amount.notna().cumsum().ge(HISTORY) & amount.notna())
        codes = sorted(eligible.columns[eligible.any()])
        (OUT/"train_new_codes.json").write_text(json.dumps(codes,indent=2),encoding="utf-8")
        first = {code:eligible.index[eligible[code]].min() for code in codes}
        pd.Series(first,name="first_eligible").rename_axis("code").to_csv(OUT/"train_eligibility.csv")
    extra = raw.loc[raw.code.isin(codes)].copy()
    extra.date = pd.to_datetime(extra.date)
    price = extra.pivot(index="date",columns="code",values=["open","close","volume"])
    assert set(price["close"])==set(codes) and price.index.difference(baseline.index).empty
    blocks = {col:pd.concat([baseline[col],price[col].reindex(baseline.index)],axis=1).sort_index(axis=1)
              for col in ("open","close","volume")}
    pd.concat(blocks,axis=1).to_csv(OUT/f"{stage}_bars.csv")
    start,end = SPAN[stage]
    archive = OUT/f"raw_{stage}"
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(distribution,(code,archive,start,end)) for code in codes]
        split_notices = official_notices("拆分",archive/"split_notices",start,end,pool)
        cash_notices = [e for label,name in KEYWORDS
                        for e in official_notices(label,archive/name,start,end,pool)]
        distributions = [j.result() for j in jobs]
    payout = [e for cash,_ in distributions for e in cash]
    splits = [e for _,records in distributions for e in records]
    previous = price["close"].reindex(baseline.index).ffill().shift()
    jump = previous/price["open"]
    jumps = [dict(code=code,date=str(day.date()),ratio=float(value))
             for (day,code),value in jump.where(jump.lt(.77)|jump.gt(1.30)).stack().dropna().items()]
    chosen = set(codes)
    info = dict(dividends=payout,provider_splits=splits,observed_jumps=jumps,
                official_split_notices=[e for e in split_notices if e["code"] in chosen])
    (OUT/f"{stage}_corporate_candidates.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf-8")
    cash = pd.DataFrame(e for e in cash_notices if e["code"] in chosen).drop_duplicates("source")
    cash.to_csv(OUT/f"{stage}_cash_notices.csv",index=False)
    print(f"{stage}: {len(codes)} additions, {len(extra)} traded rows, {len(payout)} dividends, "
          f"{len(cash)} cash notices, {len(jumps)} price discontinuities")
    print([(e["code"],e["date"],round(e["ratio"],3)) for e in jumps],flush=True)


def verify(stage):
    if stage=="validation":
        from .stability_new_listings_v12 import read_lock

        read_lock()
    verify_partition(stage)


def verify_partition(stage):
    raw = OUT/f"raw_{stage}"
    archive = raw/"audited_split_pdfs"
    archive.mkdir(exist_ok=True)
    bars = pd.read_csv(OUT/f"{stage}_bars.csv",header=[0,1],index_col=0,parse_dates=True)
    events = json.loads((OUT/f"{stage}_corporate_candidates.json").read_text(encoding="utf-8"))
    first = {code:str(bars["close"][code].first_valid_index().date())
             for code in json.loads((OUT/"train_new_codes.json").read_text(encoding="utf-8"))}
    if stage=="train":
        share_conversions = [e for e in events["provider_splits"] if e["ratio"]<1]
        assert all(e["record_date"]<first[e["code"]] for e in share_conversions),share_conversions
        pd.DataFrame(share_conversions).to_csv(OUT/"training_prelisting_conversions.csv",index=False)
    jumps = events["observed_jumps"]
    splits = [split_record(jump,events,bars.index,archive) for jump in jumps]
    published = pd.read_csv(OUT/f"{stage}_cash_notices.csv")
    payouts = pd.DataFrame(events["dividends"])
    joined = payouts.merge(published,on="code",how="left")
    lag = (pd.to_datetime(joined.ex_date)-pd.to_datetime(joined.published)).dt.days
    near = joined.assign(lag=lag).loc[lag.between(0,20)].sort_values("lag")
    linked = near.drop_duplicates(["code","ex_date"]).copy()
    assert linked.source.is_unique
    remaining = published.loc[~published.source.isin(linked.source)]
    cash_archive = raw/"audited_cash_pdfs"
    cash_archive.mkdir(exist_ok=True)
    supplemental = [extract(r,cash_archive) for r in remaining.itertuples()]
    start,end = SPAN[stage]
    known = {(e["code"],e["ex_date"]) for e in events["dividends"]}
    matched = set(zip(linked.code,linked.ex_date))
    additions, exact = [],[]
    for e in supplemental:
        if not start<=e["ex_date"]<=end:
            continue
        key = (e["code"],e["ex_date"])
        if key in known:
            vendor, = [r for r in events["dividends"] if (r["code"],r["ex_date"])==key]
            assert all(abs(e[k]-v)<1e-10 if k=="per_share" else e[k]==v for k,v in vendor.items())
            matched.add(key)
            exact.append(e)
        else:
            additions.append(e)
    assert known==matched,known-matched
    pd.concat([linked,pd.DataFrame(exact+additions)],ignore_index=True).to_csv(
        OUT/f"{stage}_cash_reconciliation.csv",index=False)
    clean = {"splits":splits,"dividends":events["dividends"]+
             [{k:v for k,v in e.items() if k not in ("source","published")} for e in additions]}
    indexes = set(bars.index.strftime("%Y-%m-%d"))
    for e in clean["dividends"]:
        assert start<=e["record_date"]<e["ex_date"]<=end and e["record_date"]>=first[e["code"]]
        assert e["record_date"] in indexes and e["ex_date"] in indexes
        assert e["payment_date"]>=e["ex_date"] and (e["payment_date"] in indexes or e["payment_date"]>end)
        assert e["per_share"]>0
    (OUT/f"{stage}_extra_events.json").write_text(json.dumps(clean,indent=2),encoding="utf-8")
    print(f"{stage}: {len(clean['dividends'])} linked cash distributions, {len(splits)} verified splits")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=tuple(SPAN))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    (verify if args.verify else collect)(args.stage)
