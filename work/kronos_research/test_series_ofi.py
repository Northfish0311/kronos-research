"""Offline checks for first-hour OFI calculations and partial gzip downloads."""
import gzip
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import series_12_quotes as quotes


ASSET = "BTCUSDT"
ISSUE = pd.Timestamp("2025-01-01T01:00:00Z")
STOP = ISSUE.value // 1000
HEADER = quotes.HEADER + b"\n"


def tick(minute, bid_size=8, ask_size=6, bid=100, ask=101):
    us = STOP - (60 - minute) * 60_000_000
    return f"binance,{ASSET},,{us},{ask_size},{ask},{bid},{bid_size}\n".encode()


# At fixed prices, the first two transitions contribute +5 and -2.
ROWS = [tick(0, 2, 3), tick(1, 10, 6)] + [tick(i) for i in range(2, 60)]
BODY = b"".join(ROWS)


class QuoteChecks(unittest.TestCase):
    def test_all_price_changes(self):
        for bid, buy in [(99, -2), (100, 5), (101, 7)]:
            for ask, sell in [(109, -11), (110, -8), (111, 3)]:
                value = quotes.contributions(np.array([100, bid]), np.array([2, 7]),
                                             np.array([110, ask]), np.array([3, 11]))
                self.assertEqual(value.tolist(), [buy + sell])

    def test_cutoff_and_digest(self):
        for ending in (tick(60), tick(60, 1000000) + tick(61, 1), tick(61, 1)):
            row = quotes.summarize(ASSET, ISSUE, HEADER + BODY + ending)
            self.assertEqual(row["reason"], "ok")
            self.assertEqual(row["events"], 60)
            self.assertEqual(row["max_gap_us"], 60_000_000)
            self.assertEqual(row["prefix_sha256"], hashlib.sha256(BODY).hexdigest())
            self.assertAlmostEqual(row["ofi"], 3 / 7)
        with self.assertRaises(AssertionError):
            quotes.summarize(ASSET, ISSUE, HEADER + BODY)
        flat = b"".join(tick(i) for i in range(61))
        self.assertEqual(quotes.summarize(ASSET, ISSUE, HEADER + flat)["ofi"], 0)

    def test_quality_gate(self):
        for rows, reason in [
            (ROWS[2:], "gap_over_60s"),
            (ROWS[:30] + ROWS[31:], "gap_over_60s"),
            (ROWS[:-1], "gap_over_60s"),
            (ROWS[:3] + [tick(1)] + ROWS[3:], "clock_reversal"),
            ([tick(0, 0)] + ROWS[1:], "invalid_quote"),
            ([tick(0, ask_size="inf")] + ROWS[1:], "invalid_quote"),
            ([tick(0, ask=100)] + ROWS[1:], "locked_or_crossed"),
            ([tick(0, ask=99)] + ROWS[1:], "locked_or_crossed"),
        ]:
            with self.subTest(reason=reason):
                row = quotes.summarize(ASSET, ISSUE, HEADER + b"".join(rows) + tick(60))
                self.assertIn(reason, row["reason"].split(","))
                self.assertNotIn("ofi", row)

    def test_gzip_resume(self):
        first = gzip.compress(HEADER + BODY)
        second = gzip.compress(tick(60))
        offset = len(first) + 5
        with TemporaryDirectory() as tmp, patch.object(quotes, "CACHE", Path(tmp)), \
                patch.object(quotes.requests, "Session") as session:
            part = Path(tmp) / (quotes.key(ASSET, ISSUE) + ".part")
            part.write_bytes(first + second[:5])
            self.assertIsNone(quotes.read_prefix(part, STOP))
            get = session.return_value.__enter__.return_value.get
            response = get.return_value.__enter__.return_value
            response.status_code = 206
            size = len(first) + len(second)
            response.headers = {"Content-Range": f"bytes {offset}-{size - 1}/{size}"}
            response.iter_content.return_value = [second[5:]]
            row = quotes.fetch(ASSET, ISSUE, force=False)
            self.assertTrue(get.call_args.kwargs["headers"]["Range"].startswith(f"bytes={offset}-"))
            self.assertEqual(quotes.read_prefix(part, STOP), HEADER + BODY + tick(60))
            self.assertAlmostEqual(row["ofi"], 3 / 7)
            self.assertEqual(quotes.fetch(ASSET, ISSUE, force=False), row)
            get.assert_called_once()


if __name__ == "__main__":
    unittest.main()
