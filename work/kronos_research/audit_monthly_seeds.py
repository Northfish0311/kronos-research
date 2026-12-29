"""Study 25: reproduce monthly contexts and three sets of endpoint means offline."""
from datetime import datetime
from hashlib import sha256
from math import isfinite
from statistics import mean

from .audit_excursions import check, rows
from .audit_history import COINS, H, check as check_hash, load
from .audit_seeds import metadata


PROTOCOL = "d4a8e5315d439e5c1791b1e83ffec441a816c74ebf947d7701c1564ede739de0"
MASKS = (0, 0x9e3779b9, 0x243f6a88)


def history(out, source, asset):
    name = asset + ".csv"
    head, *data = (source/name).read_bytes().splitlines()
    # Study 20 read its older extension at round-trip precision. The later
    # CSVs used the default pandas parser. Its digit-by-digit accumulation
    # changed nine BTC quote amounts by one ULP when serializing the context.
    for folder in ("kronos-two-year-2026-11-02/data", "github-kronos-study-20261225/extension"):
        header, *lines = (out/folder/name).read_bytes().splitlines()
        assert head == header
        for line in lines:
            fields = line.split(b",")
            whole, fraction = fields[6].split(b".")
            amount = float(whole)
            for digit in fraction:
                amount = amount*10 + (digit - 48)
            fields[6] = str(amount / 10**len(fraction)).encode("ascii")
            data.append(b",".join(fields))
    index = {line.split(b",", 1)[0].decode("ascii"): i for i, line in enumerate(data)}
    assert len(index) == len(data) == 44339
    return head, data, index


def originals(out, source, archive, read_closes):
    hashes = {r["file"]: r["sha256"] for r in archive["files"]}
    assert len(archive["files"]) == len(hashes) == 232
    model = archive["model"]
    base = load(out/"kronos-two-year-2026-11-02/protocol.json")["seed"]
    dates = [r["issued_at"] for r in rows(source/"calendar.csv") if r["eligible"] == "1"]
    assert len(dates) == len(set(dates)) == 58
    records = list(rows(source/"windows.csv"))
    assert len(records) == 116
    for asset in COINS:
        head, data, index = history(out, source, asset)
        panel = [r for r in records if r["asset"] == asset]
        assert [r["issued_at"] for r in panel] == dates
        assert sum(r["overlap_16_18"] == "0" for r in panel) == 46
        for r in panel:
            stamp = r["issued_at"]
            t = datetime.fromisoformat(stamp)
            i = index[stamp]
            assert t == t.replace(day=15, hour=12, minute=0, second=0, microsecond=0)
            assert t.utcoffset().total_seconds() == 0 and r["due"] == str(t+120*H)
            assert index[str(t-1024*H)] == i-1024 and index[str(t+119*H)] == i+119
            prices = [float(data[j].split(b",")[4]) for j in (i-1, i, i+119)]
            assert prices == [float(r[k]) for k in ("anchor", "entry", "actual")]
            seed = int(sha256((asset+str(t-H)+str(base)).encode()).hexdigest()[:8], 16)
            for n in (400, 1024):
                context = sha256(b"\r\n".join([head, *data[i-n:i], b""])).hexdigest()
                stem = asset + t.strftime("_%Y%m%d_") + str(n)
                sample = source/"samples"/(stem+".npz")
                digest = hashes.pop(sample.name)
                check_hash(sample, digest)
                meta = dict(asset=asset, issued_at=stamp, lookback=n, seed=seed, count=64,
                            context=context, protocol=archive["protocol"], T=.7, top_p=.9,
                            tokenizer=model["Kronos-Tokenizer-2k_sha256"], model=model["Kronos-mini_sha256"])
                assert metadata(sample) == meta, sample.name
                p0 = mean(read_closes(sample)[119::120])
                assert p0 == float(r["raw"+str(n)])
                yield r, meta, stem, digest, p0
    assert not hashes


def window(row, batch):
    anchor, entry, actual = [float(row[k]) for k in ("anchor", "entry", "actual")]
    pool = mean(batch)

    def sign(price):
        return (price > anchor) - (price < anchor)

    votes = [sign(p) for p in batch]
    return dict(due=row["due"], overlap_16_18=int(row["overlap_16_18"]), overlap_09=int(row["overlap_09"]),
                seen_03=int(row["seen_03"]), anchor=anchor, entry=entry, actual=actual,
                short_pct=100*(.9995*.999 - actual/entry*1.0005*1.001),
                s0=batch[0], s1=batch[1], s2=batch[2], pooled3=pool,
                disagreement=int(len(set(votes)) > 1), changed=int(sign(pool) != votes[0]),
                down_votes=votes.count(-1))


def check_monthly_seeds(root, read_closes):
    out = root/"outputs"
    series = out/"kronos-series-20261227"
    source, folder = series/"20_history", series/"25_monthly_seeds"
    check_hash(folder/"protocol.json", PROTOCOL)
    plan = load(folder/"protocol.json")
    check_hash(source/"verification.json", plan["source"])
    check_hash(source/"inference.json", plan["archive"])
    prior = load(source/"verification.json")
    for table in ("calendar.csv", "windows.csv"):
        check_hash(source/table, prior["files"][table])
    archive = load(source/"inference.json")
    info = load(folder/"inference.json")
    check_hash(root/"work/kronos_research/series_25_paths.py", info["source"])
    assert info["archive"] == plan["archive"] and info["protocol"] == PROTOCOL
    assert info["model"] == archive["model"] and info["engine"] == archive["engine"]
    assert info["gpu"] == load(series/"16_context/cache_benchmark.json")["gpu"]
    assert [(p["start_length"], p["steps"], p["passed"]) for p in info["parity"]] == [
        (400, 5, True), (1024, 5, True)]
    for step in info["parity"]:
        for field in ("max_logit_error_s1", "max_logit_error_s2"):
            assert isfinite(step[field]) and step[field] >= 0
    files = {r["file"]: r["sha256"] for r in info["files"]}
    assert info["files"] == load(folder/"samples.json") and len(files) == len(info["files"]) == 464
    assert set(files) == {p.name for p in (folder/"samples").glob("*.npz")}
    windows, seeds = {}, {}
    for row, meta, stem, digest, p0 in originals(out, source, archive, read_closes):
        key = (row["asset"], row["issued_at"])
        batch = [p0]
        for i, mask in enumerate(MASKS):
            seed = meta["seed"] ^ mask
            assert seeds.setdefault((*key, i), seed) == seed
            if i:
                path = folder/"samples"/f"{stem}_s{i}.npz"
                check_hash(path, files.pop(path.name))
                expected = dict(meta, seed=seed, protocol=PROTOCOL, batch=i, original=digest)
                assert metadata(path) == expected, path.name
                batch.append(mean(read_closes(path)[119::120]))
        windows[(*key, str(meta["lookback"]))] = window(row, batch)
    assert not files and len(windows) == 232 and len(seeds) == len(set(seeds.values())) == 348
    check(folder/"windows.csv", "asset issued_at lookback", windows)
    print("25 verified 232 monthly contexts, 464 fresh batches and 232 pooled forecasts")
