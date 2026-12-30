"""Verify xarg-data H1 and M1 files, emit local UTC bid/ask OHLC and provenance."""
import argparse
from hashlib import sha256
import json
import lzma
from pathlib import Path
import struct

import numpy as np
import pandas as pd

REFERENCE = '9b3b63870787acb2c0fc36fe4f2f40118617d8c3'
SIDES = ("bid", "ask")
FIELDS = ("open", "high", "low", "close")
PRICES = [s+"_"+f for s in SIDES for f in FIELDS]


def decode(path, symbol, kind, hashes):
    blob = path.read_bytes()
    hashes[path.name] = sha256(blob).hexdigest()
    meta, body = lzma.decompress(blob).split(b"\n", 1)
    head = json.loads(meta)
    assert (head["symbol"], head["kind"], head["point"], head["source"]) == (symbol,kind,.001,"dukascopy")
    assert head["format"] == "xm1-1" and head["cols"] == "dt bo bh bl bc ao ah al ac bv av".split()
    dt, bo, bh, bl, bc, ao, ah, al, ac, bv, av = np.frombuffer(body, "<i4").reshape(11, head["n"])
    ts = pd.to_datetime(head["t0"] + dt.cumsum()*60, unit="s", utc=True)
    assert ts.is_monotonic_increasing and ts.is_unique and (ts.year == head["year"]).all()
    if kind == "h1":
        assert (ts.minute == 0).all()
    else:
        assert (ts.month == head["month"]).all() and min(ts.day) >= head["first_day"] and max(ts.day) <= head["last_day"]
    c = (bo + bc).cumsum()
    o = c - bc
    bid = np.array([o, np.maximum(o, c) + bh, np.minimum(o, c) - bl, c])
    ask = bid + np.array([ao, ah, al, ac])
    assert (bid > 0).all() and (bid <= ask).all(), path.name
    for op, hi, lo, close in (bid, ask):
        assert ((hi >= np.maximum(op, close)) & (lo <= np.minimum(op, close))).all(), path.name
    frame = pd.DataFrame(np.vstack((bid, ask)).T, columns=PRICES, index=ts)
    for name, vol in zip(SIDES, (bv, av)):
        values = vol.view("<f4").astype(float)
        assert np.isfinite(values).all() and (values >= 0).all()
        frame[name+"_volume"] = values
    return frame


def hourly(minutes):
    groups = minutes.groupby(minutes.index.floor("h"))
    how = {k: op for k, op in zip(PRICES, ["first", "max", "min", "last"] * 2)}
    out = groups.agg({**how, "bid_volume": "sum", "ask_volume": "sum"})
    out["observed_minutes"] = groups.size()
    return out


def direct(raw, symbol, day, hashes):
    day_label = f"2026-12-{day:02}"
    sides = []
    for side in SIDES:
        path = raw/"duka"/f"{symbol}-{day_label}-{side.upper()}_candles_min_1.bi5"
        blob = path.read_bytes()
        hashes[path.name] = sha256(blob).hexdigest()
        payload = lzma.decompress(blob, format=lzma.FORMAT_ALONE)
        labels = ["seconds"] + [side + "_" + f for f in ("open","close","low","high","volume")]
        df = pd.DataFrame(struct.iter_unpack(">5If", payload), columns=labels)
        assert df.seconds.tolist() == list(range(0, 86400, 60))
        df.index = pd.Timestamp(day_label, tz="UTC") + pd.to_timedelta(df.pop("seconds"), unit="s")
        df.index.name = None
        sides.append(df)
    data = pd.concat(sides, axis=1)
    assert (data[["ask_volume","bid_volume"]] >= 0).all().all()
    data = data.loc[(data.bid_volume > 0) | (data.ask_volume > 0)]
    for field in FIELDS:
        assert (data["ask_"+field] >= data["bid_"+field]).all()
    for side in SIDES:
        o,h,l,c = [data[side+"_"+x] for x in FIELDS]
        assert ((h >= np.maximum(o,c)) & (l <= np.minimum(o,c)) & (l > 0)).all()
    return data


def ticks(raw, symbol, day, hour, hashes):
    label = f"2026-12-{day:02}-{hour:02}"
    path = raw/"duka"/f"{symbol}-{label}h_ticks.bi5"
    blob = path.read_bytes()
    hashes[path.name] = sha256(blob).hexdigest()
    quotes = pd.DataFrame(struct.iter_unpack(">3I2f", lzma.decompress(blob)),
                          columns=["ms", "ask", "bid", "ask_volume", "bid_volume"])
    base = pd.Timestamp(f"2026-12-{day:02} {hour:02}:00Z")
    assert base + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")
    assert quotes.ms.is_monotonic_increasing and quotes.ms.between(0, 3599999).all()
    assert quotes.ms.iloc[0] < 60000 and quotes.ms.iloc[-1] >= 3540000
    assert (quotes.ask >= quotes.bid).all() and (quotes.bid > 0).all()
    row = {"observed_minutes": (quotes.ms // 60000).nunique(), "origin": "dukascopy_ticks"}
    for side in SIDES:
        p = quotes[side]
        for f, value in zip(FIELDS, (p.iloc[0], p.max(), p.min(), p.iloc[-1])):
            row[side+"_"+f] = value
        # Tick volumes and aggregate candle volumes need not use the same convention.
        row[side+"_volume"] = np.nan
    return pd.DataFrame([row], index=[base])


def prepare(raw, symbol, hashes):
    history = pd.concat([decode(raw / f"{symbol}-{year}.xz", symbol, "h1", hashes)
                         for year in range(2014, 2027)])
    assert history.index.is_monotonic_increasing and history.index.is_unique
    assert history.index[-1] == pd.Timestamp("2026-11-30 23:00Z")
    recent = pd.concat([decode(raw / f"{symbol}-2026-{start}.xz", symbol, "m1", hashes)
                        for start in ("11-22", "12-01", "12-08", "12-15")])
    assert recent.index.is_unique and recent.index.is_monotonic_increasing
    agg = hourly(recent)
    old = agg[agg.index < "2026-12-01"]
    ref = history[history.index >= "2026-11-22"]
    pd.testing.assert_frame_equal(ref[PRICES], old[PRICES], check_freq=False)
    extension = agg[agg.index >= "2026-12-01"].copy()
    assert extension.index[-1] == pd.Timestamp("2026-12-21 23:00Z")
    history["origin"] = "xarg_h1"
    extension["origin"] = "xarg_m1"
    start = 18
    ref_day = direct(raw, symbol, start, hashes)
    pd.testing.assert_frame_equal(ref_day[PRICES], recent[recent.index.date == ref_day.index[0].date()][PRICES],
                                  check_freq=False, check_dtype=False)
    daily = pd.concat([direct(raw, symbol, day, hashes) for day in range(22, 30)])
    extra = hourly(daily)
    extra["origin"] = "dukascopy_m1"
    prior = ticks(raw, symbol, 29, 23, hashes)
    pd.testing.assert_frame_equal(prior[PRICES], extra.tail(1)[PRICES], check_names=False, check_freq=False)
    latest = pd.concat([ticks(raw, symbol, 30, hour, hashes) for hour in (0, 1)])
    full = pd.concat([history, extension, extra, latest])
    assert full.index.is_monotonic_increasing and full.index.is_unique
    assert full.index[-1] == pd.Timestamp("2026-12-30 01:00Z")
    full.index.name = "time_utc"
    full[PRICES] = full[PRICES] * .001
    for f in FIELDS:
        full[f] = (full["bid_"+f] + full["ask_"+f]) / 2
    stats = dict(first=full.index[0].isoformat(), last=full.index[-1].isoformat(), h1=len(history),
                 overlap_hours=len(old), added_hours=len(extension),
                 direct_overlap_day=start, matched_minutes=len(ref_day), direct_hours=len(extra),
                 tick_hours=len(latest), incomplete_minutes=int((full.observed_minutes < 60).sum()),
                 total=len(full), max_gap_hours=full.index.to_series().diff().max().total_seconds()/3600,
                 annual=full.groupby(full.index.year).size().to_dict())
    return full, stats


def main(base):
    if not __debug__:
        raise RuntimeError("Run without -O")
    hashes, result, frames = {}, {}, {}
    for sym in ("XAUUSD","XAGUSD"):
        frames[sym], result[sym] = prepare(base/"raw", sym, hashes)
    a,b = [x.index for x in frames.values()]
    result.update(shared=len(a.intersection(b)), only_gold=len(a.difference(b)), only_silver=len(b.difference(a)))
    dest = base / "verified"
    dest.mkdir(exist_ok=True)
    for sym, df in frames.items():
        out = dest / (sym + "_H1.csv")
        df.to_csv(out, float_format="%.8f", lineterminator="\n")
        result[sym]["csv_sha256"] = sha256(out.read_bytes()).hexdigest()
    print(json.dumps(result, indent=2))
    result.update(xarg_commit=REFERENCE, inputs=hashes)
    (dest/"inventory.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="local directory containing raw/")
    main(parser.parse_args().folder)
