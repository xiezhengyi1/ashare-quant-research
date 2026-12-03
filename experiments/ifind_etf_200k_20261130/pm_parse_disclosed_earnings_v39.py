"""Parse direction only from archived, date-bounded official earnings notices."""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


BASE = Path(__file__).resolve().parent
ROOT = BASE / "stability_v2_60pct"
SOURCE = ROOT / "earnings_panel_v38" / "earliest_fold_official_documents.csv"
DOCUMENTS = ROOT / "earliest_official_v38" / "official_documents"
OUT = ROOT / "official_scored_v39"
NUM = r"[+\-]?\d[\d,]*(?:\.\d+)?"
NUMBER = re.compile(NUM + r"%?")
PARENT = re.compile(r"归属(?:于)?(?:母公司(?:所有者|股东)|上市公司股东|公司股东|上市公司)[^净]{0,90}?净(?:利润|亏损)|归母净利润")
STOP = re.compile(r"扣除|非经常性损益|基本每股收益|营业收入|营业利润|利润总额|EBITDA|息税")
CHANGE = re.compile(r"(?:同比|比上年同期|较上年同期|与上年同期相比|与上年同期)(?:相比)?"
                    r"(?P<verb>减少亏损|减亏|增长|增加|上升|上涨|提升|提高|下降|减少|降低|下滑|扩大|降幅|增幅|变动|增减)"
                    r"(?:约|为|幅度|分别|在|[:：])*(?P<a>"+NUM+r")[%％]"
                    r"(?:(?:至|到|[-~—–～])(?P<b>"+NUM+r")[%％]?)?")
AMOUNT = re.compile(r"(?P<state>盈利|亏损)[:：]?(?P<a>"+NUM+r")(?P<u1>亿元|万元|元)"
                    r"(?:(?:至|到|[-~—–～])(?P<b>"+NUM+r")(?P<u2>亿元|万元|元)?)?")
NARRATIVE_AMOUNT = re.compile(r"(?:人民币)?(?P<a>"+NUM+r")(?P<u1>亿元|万元|千元|元)?"
                              r"(?:(?:至|到|[-~—–～])(?:人民币)?(?P<b>"+NUM+r")(?P<u2>亿元|万元|千元|元)?)?")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    return float(value.replace(",", ""))


def sign(value):
    return "up" if value > 0 else "down" if value < 0 else "flat"


def compact(raw):
    chars, offsets = [], []
    for offset, char in enumerate(raw):
        if not char.isspace():
            chars.append("-" if char in "−－" else char)
            offsets.append(offset)
    return "".join(chars), offsets


def evidence(raw, offsets, start, end):
    return raw[offsets[start]:offsets[end-1]+1]


def period(title, text):
    title = re.sub(r"二[〇零○]二四", "2024", title)
    title = re.sub(r"二[〇零○]二五", "2025", title)
    years = set(re.findall(r"20\d{2}", title))
    if len(years) != 1 or not years.issubset({"2024", "2025"}):
        return None
    year = next(iter(years))
    if year not in text:
        return None
    if re.search("第一季度|一季度|一季报", title):
        return year+"Q1" if re.search("第一季度|一季度|一季报|3月31日", text[:2500]) else None
    if re.search("前三季度|第三季度|三季度", title):
        return year+"Q3" if re.search("前三季度|第三季度|三季度|9月30日", text[:2500]) else None
    if re.search("半年度|半度|上半年|中期", title):
        return year+"H1" if re.search("半年度|半度|上半年|中期|6月30日", text[:2500]) else None
    if re.search("年度|全年", title):
        return year+"FY" if re.search("年度|全年|12月31日", text[:2500]) else None
    return None


def third_party(title):
    match = re.search(r"关于(.+?)(?:202[45]|二[〇零○]二[四五])", title)
    if not match:
        return False
    subject = match.group(1).replace("自愿披露", "").replace("披露", "")
    return bool(subject)


def parent_matches(text):
    for match in PARENT.finditer(text):
        before = text[max(0, match.start()-40):match.start()]
        if re.search(r"(?:扣除非经常性损益|扣除非经常性|扣非|经调整|非《国际财务报告准则》).{0,25}$", before):
            continue
        if "扣除" in match.group() or "非经常" in match.group():
            continue
        yield match


def yoy_direction(raw, text, offsets):
    found = []
    for parent in parent_matches(text):
        start = parent.start()
        end = min(len(text), parent.end()+180)
        stop = STOP.search(text, parent.end(), end)
        if stop:
            end = stop.start()
        change = CHANGE.search(text, start, end)
        if not change:
            continue
        gap = text[parent.end():change.start()] if change.start() >= parent.end() else ""
        if "。" in gap and any(not re.match(r"(?:与|较|比|同比)上?年?同?期?", part) for part in gap.split("。")[1:] if part):
            continue
        a = number(change.group("a"))
        b = number(change.group("b")) if change.group("b") else a
        verb = change.group("verb")
        loss_subject = bool(re.search(r"亏损(?:幅度|额|金额)?$", text[max(parent.start(), change.start()-12):change.start()]))
        loss_reduction = verb in ("减亏", "减少亏损") or (loss_subject and verb in ("下降", "减少", "降低", "下滑"))
        if loss_reduction:
            a, b = abs(a), abs(b)
        elif loss_subject and verb in ("增长", "增加", "上升", "上涨", "扩大"):
            a, b = -abs(a), -abs(b)
        elif verb in ("下降", "减少", "降低", "下滑", "降幅") and not (a*b < 0):
            a, b = -abs(a), -abs(b)
        elif verb in ("增长", "增加", "上升", "上涨", "提升", "提高", "增幅") and a >= 0 and b >= 0:
            a, b = abs(a), abs(b)
        value = (a+b)/2
        found.append(dict(direction=sign(value), metric_value=value, metric_unit="percent_midpoint",
                          method="parent_yoy", evidence_text=evidence(raw, offsets, parent.start(), max(parent.end(), change.end()))))
    directions = {x["direction"] for x in found}
    if len(directions) == 1:
        return found[0]
    if len(directions) > 1:
        return dict(direction="unknown", method="unknown", unknown_reason="conflicting_parent_yoy",
                    evidence_text=found[0]["evidence_text"], conflicting_evidence=found[1]["evidence_text"])
    return None


def line_entries(raw):
    return [(m.start(), m.end(), m.group().strip()) for m in re.finditer(r"[^\r\n]+", raw) if m.group().strip()]


def parent_rows(raw):
    lines = line_entries(raw)
    for i, (_, _, line) in enumerate(lines):
        clean = re.sub(r"\s+", "", line)
        if not re.match(r"归属(?:于)?(?:上市公司|母公司|公司股东)|归母", clean):
            continue
        previous_line = re.sub(r"\s+", "", lines[i-1][2]) if i else ""
        if re.search(r"扣除非经常性损益后?的?$|扣非后?的?$", previous_line):
            continue
        joined = ""
        for j in range(i, min(i+5, len(lines))):
            joined += re.sub(r"\s+", "", lines[j][2])
            if "扣除非经常" in joined or "非经常性损益" in joined:
                break
            if "净利润" not in joined:
                continue
            if not re.search(r"归属(?:于)?(?:上市公司|母公司|公司股东)|归母", joined):
                break
            end = j
            while len(NUMBER.findall(joined)) < 2 and end+1 < min(i+6, len(lines)):
                candidate = re.sub(r"\s+", "", lines[end+1][2])
                if re.match(r"扣除|基本|营业|利润总额|归属", candidate):
                    break
                end += 1
                joined += candidate
            start_offset = lines[i][0]
            stop_offset = lines[end][1]
            header_start = lines[max(0, i-12)][0]
            header_original = raw[header_start:start_offset]
            header = re.sub(r"\s+", "", header_original)
            yield joined, raw[start_offset:stop_offset], header, header_original
            break


def flash_amount(raw):
    results, conflict = [], None
    for row, original, header, header_original in parent_rows(raw):
        if "上年同期" not in header or "本报告期" not in header:
            continue
        if re.search("调整前|调整后|重述前|重述后", header):
            continue
        tokens = NUMBER.findall(original.replace("−", "-").replace("－", "-"))
        values = [x for x in tokens if not x.endswith("%")]
        if len(values) < 2:
            continue
        current, previous = map(number, values[:2])
        reported_change = number(tokens[2].rstrip("%")) if len(tokens) >= 3 else None
        if reported_change is not None and abs(reported_change) > .05 and sign(current-previous) != sign(reported_change):
            conflict = dict(direction="unknown", method="unknown", unknown_reason="amount_yoy_conflict",
                            evidence_text=original, header_evidence=header_original)
            continue
        results.append(dict(direction=sign(current-previous), metric_value=current-previous,
                            metric_unit="reported_amount_difference", method="parent_amount_vs_prior",
                            current_amount=current, previous_amount=previous, reported_yoy=reported_change,
                            evidence_text=original, header_evidence=header_original))
    if conflict:
        return conflict
    if len({x["direction"] for x in results}) == 1:
        return results[0]
    if len({x["direction"] for x in results}) > 1:
        return dict(direction="unknown", method="unknown", unknown_reason="conflicting_parent_amounts",
                    evidence_text=results[0]["evidence_text"], conflicting_evidence=results[1]["evidence_text"])
    return None


def forecast_amount(raw):
    results = []
    scales = {"元": 1., "万元": 10000., "亿元": 100000000.}
    for row, original, header, header_original in parent_rows(raw):
        if "上年同期" not in header or "本报告期" not in header:
            continue
        found = list(AMOUNT.finditer(row))
        if len(found) < 2:
            continue
        crosses = len(found) >= 2 and re.fullmatch(r"(?:至|到|[-~—–～])", row[found[0].end():found[1].start()])
        if crosses and len(found) < 3:
            continue
        current = found[:2] if crosses else found[:1]
        prior = found[2] if crosses else found[1]
        values = []
        for item in (*current, prior):
            factor = -1. if item.group("state") == "亏损" else 1.
            a = factor*abs(number(item.group("a")))*scales[item.group("u1")]
            b = factor*abs(number(item.group("b")))*scales[item.group("u2") or item.group("u1")] if item.group("b") else a
            values.append((a+b)/2)
        forecast = sum(values[:-1])/len(values[:-1])
        previous = values[-1]
        results.append(dict(direction=sign(forecast-previous), metric_value=forecast-previous,
                            metric_unit="CNY_midpoint_difference", method="parent_amount_vs_prior",
                            current_amount=forecast, previous_amount=previous, evidence_text=original,
                            header_evidence=header_original))
    if len({x["direction"] for x in results}) == 1:
        return results[0]
    return None


def narrative_amount(raw, text, offsets, report_period):
    heading = re.search(r"上年同期(?:业绩|经营业绩|经营情况|财务数据)?情况", text)
    if heading:
        cutoff = heading.start()
        prior_start = heading.end()
    else:
        suffix = "前三季度" if report_period.endswith("Q3") else "半年度" if report_period.endswith("H1") else "年度"
        prior = re.search(str(int(report_period[:4])-1)+"年"+suffix, text)
        if not prior:
            return None
        cutoff, prior_start = prior.start(), prior.end()
    scales = {"元": 1., "千元": 1000., "万元": 10000., "亿元": 100000000.}

    def value(parent, limit):
        start = parent.end()
        amount = next((m for m in NARRATIVE_AMOUNT.finditer(text, start, min(limit, start+90))
                       if m.group("u1") or m.group("u2")), None)
        if not amount:
            return None
        between = text[start:amount.start()]
        if re.search(r"同比|上年同期|增加|减少|下降|增长|每股|营业|扣除|归属|[。；;]", between):
            return None
        unit1, unit2 = amount.group("u1") or amount.group("u2"), amount.group("u2") or amount.group("u1")
        a = number(amount.group("a"))*scales[unit1]
        b = number(amount.group("b"))*scales[unit2] if amount.group("b") else a
        if "净亏损" in parent.group():
            a, b = -abs(a), -abs(b)
        return (a+b)/2, amount.end()

    current = None
    for parent in parent_matches(text[:cutoff]):
        result = value(parent, cutoff)
        if result:
            current = parent, result
            break
    previous = None
    for parent in parent_matches(text):
        if parent.start() < prior_start:
            continue
        result = value(parent, min(len(text), prior_start+450))
        if result:
            previous = parent, result
            break
    if current and previous and not re.search("重述前|重述后|调整前|调整后", text[current[0].start():previous[1][1]]):
        new, old = current[1][0], previous[1][0]
        return dict(direction=sign(new-old), metric_value=new-old, metric_unit="CNY_midpoint_difference",
                    method="parent_amount_vs_prior", current_amount=new, previous_amount=old,
                    evidence_text=evidence(raw, offsets, current[0].start(), previous[1][1]),
                    current_evidence=evidence(raw, offsets, current[0].start(), current[1][1]),
                    previous_evidence=evidence(raw, offsets, previous[0].start(), previous[1][1]))
    return None


def explicit_type(title, raw):
    types = []
    for match in re.finditer(r"[☑√✔✓■☒]\s*(同向上升|同向下降|扭亏为盈|由盈转亏|业绩预增|业绩预减)", raw):
        value = "up" if match.group(1) in ("同向上升", "扭亏为盈", "业绩预增") else "down"
        types.append(dict(direction=value, metric_value=None, metric_unit=None, method="explicit_forecast_type",
                          evidence_text=match.group()))
    title_match = re.search(r"业绩(预增|预减|扭亏)", title)
    text, offsets = compact(raw)
    position = text.find(title_match.group()) if title_match else -1
    if title_match and position >= 0:
        value = "down" if title_match.group(1) == "预减" else "up"
        types.append(dict(direction=value, metric_value=None, metric_unit=None, method="explicit_forecast_type",
                          evidence_text=evidence(raw, offsets, position, position+len(title_match.group()))))
    if len({x["direction"] for x in types}) == 1:
        return types[0]
    return None


def parse(row, documents=DOCUMENTS):
    pdf = documents / f"{row['announcement_id']}.pdf"
    txt = documents / f"{row['announcement_id']}.txt"
    raw = txt.read_text(encoding="utf-8")
    text, offsets = compact(raw)
    report_period = period(row["title"], text)
    result = dict(**row, report_period=report_period, version="correction" if re.search("更正|修正", row["title"]) else "initial_or_other",
                  direction="unknown", method="unknown", unknown_reason="no_supported_parent_metric",
                  evidence_text="", pdf_sha256=sha(pdf), text_sha256=sha(txt), event_role="single", related_announcement_id=None)
    if row["code"] not in text[:1000]:
        result["unknown_reason"] = "security_code_not_verified"
        result["evidence_text"] = raw[:1000]
        return result
    if third_party(row["title"]):
        result["unknown_reason"] = "third_party_subject"
        result["evidence_text"] = raw[:1500]
        return result
    if not report_period:
        result["unknown_reason"] = "report_period_unconfirmed"
        result["evidence_text"] = raw[:1000]
        return result
    previous_version = re.search(r"前次业绩预告|更正前|修正前", text) if result["version"] == "correction" else None
    if previous_version:
        corrected = re.compile(r"(?:更正|修正)后的?(?:业绩预告|预计业绩|预计情况|业绩情况)").search(text, previous_version.end())
        if not corrected:
            result["unknown_reason"] = "correction_section_unconfirmed"
            result["evidence_text"] = raw[:1500]
            return result
        raw = raw[offsets[corrected.start()]:]
        text, offsets = compact(raw)
    if row["kind"] == "flash":
        scored = flash_amount(raw) or yoy_direction(raw, text, offsets)
    else:
        scored = yoy_direction(raw, text, offsets) or forecast_amount(raw) or narrative_amount(raw, text, offsets, report_period)
        contains_amount = any(m.group("u1") or m.group("u2") for m in NARRATIVE_AMOUNT.finditer(text))
        if not scored and not list(parent_matches(text)) and not contains_amount:
            scored = explicit_type(row["title"], raw)
    if scored:
        result.update(scored)
        if scored["direction"] != "unknown":
            result["unknown_reason"] = ""
    else:
        result["evidence_text"] = raw[:1500]
    return result


def canonical_title(title):
    return re.sub(r"[（(](?:更正版|修正版)[）)]", "", title)


def main(source=SOURCE, documents=DOCUMENTS, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows and len({x["announcement_id"] for x in rows}) == len(rows)
    assert all(x["kind"] in ("forecast", "flash") for x in rows)
    assert all("2024-01-01" <= x["publication_date"] < x["signal_date"] < x["first_open"] <= "2025-12-31"
               for x in rows)
    data = [parse(row, documents) for row in rows]
    groups = {}
    for row in data:
        groups.setdefault((row["code"], row["publication_date"], row["report_period"]), []).append(row)
    for group in groups.values():
        if len(group) < 2:
            continue
        corrections = [x for x in group if x["version"] == "correction"]
        originals = [x for x in group if x["version"] != "correction"]
        if len(corrections) == len(originals) == 1 and corrections[0]["kind"] == originals[0]["kind"] and \
           canonical_title(corrections[0]["title"]) == canonical_title(originals[0]["title"]) and \
           corrections[0]["direction"] == originals[0]["direction"] != "unknown":
            corrections[0]["event_role"] = "corrected_same_day_event"
            originals[0]["event_role"] = "superseded_same_day"
            corrections[0]["related_announcement_id"] = originals[0]["announcement_id"]
            originals[0]["related_announcement_id"] = corrections[0]["announcement_id"]
        else:
            for row in group:
                row.update(direction="unknown", method="unknown", unknown_reason="ambiguous_same_day_versions",
                           event_role="ambiguous_same_day")
    frame = pd.DataFrame(data)
    frame.to_csv(out/"official_direction.csv", index=False)
    (out/"official_direction.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    admitted = frame.loc[frame.direction.ne("unknown") & frame.event_role.ne("superseded_same_day")]
    admitted.to_csv(out/"admitted_events.csv", index=False)
    stats = dict(documents=len(frame), assessed=int(frame.direction.ne("unknown").sum()),
                 unknown=int(frame.direction.eq("unknown").sum()), directions=frame.direction.value_counts().to_dict(),
                 methods=frame.method.value_counts().to_dict(), unknown_reasons=frame.unknown_reason.value_counts().to_dict(),
                 same_day_roles=frame.event_role.value_counts().to_dict(),
                 admitted_events=len(admitted), input_sha256=sha(source), script_sha256=sha(Path(__file__).resolve()),
                 outputs={name:sha(out/name) for name in ("official_direction.csv", "official_direction.json", "admitted_events.csv")})
    (out/"summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--documents", type=Path, default=DOCUMENTS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.source, args.documents, args.out)
