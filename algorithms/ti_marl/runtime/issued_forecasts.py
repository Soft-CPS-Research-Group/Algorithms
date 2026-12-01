"""Select received forecast revisions independently for each channel and delivery."""

import json
import math
import os
import struct
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass
from hashlib import blake2b
from heapq import merge
from pathlib import Path
from typing import Mapping

import numpy as np

BLOCK_SECONDS = 900
HORIZON = 96
CHANNELS = ("price_eur_per_kwh", "non_shiftable_kw", "solar_kw")
# Fixed-size offset index. A year of 15-minute issues costs about 3.1 MB per
# site, independent of the number of forecast values on each JSONL line.
_INDEX_FORMAT = struct.Struct("<6dq16s")
_INDEX_DTYPE = np.dtype(
    [(name, "<f8") for name in ("issue", "receipt", "start", "period", "end", "published_end")]
    + [("offset", "<i8"), ("digest", "V16")]
)


class _ArchiveChanged(ValueError):
    """A selected offset no longer contains its indexed record."""


@dataclass(frozen=True, slots=True)
class DeliveryWindow:
    issue: float
    receipt: float
    start: float
    period: float
    end: float
    published_end: float

    @classmethod
    def from_record(cls, record):
        issue, receipt, start, period = (
            float(record[key])
            for key in (
                "issued_at_seconds",
                "received_at_seconds",
                "valid_from_seconds",
                "interval_seconds",
            )
        )
        if (
            not all(map(math.isfinite, (issue, receipt, start, period)))
            or receipt < issue
            or period <= 0
        ):
            raise ValueError("Invalid forecast interval or publication timestamps")
        end = start + period * max(len(record.get(key, ())) for key in CHANNELS)
        prices, flags = record.get(CHANNELS[0], ()), record.get("published_price", ())
        last = next(
            (
                i + 1
                for i in reversed(range(min(len(prices), len(flags))))
                if flags[i] is True and prices[i] is not None
            ),
            None,
        )
        published_end = -math.inf if last is None else start + period * last
        return cls(issue, receipt, start, period, end, published_end)


class JoinedForecast(dict):
    """Quarter-hour projection plus provenance. Auxiliary certificates stay with their issue."""

    def __init__(self, primary, targets, values, published, records, source_ids):
        super().__init__(primary)
        self.update(zip(CHANNELS, values))
        self.update(
            valid_from_seconds=(targets[0] // BLOCK_SECONDS) * BLOCK_SECONDS,
            interval_seconds=BLOCK_SECONDS,
            published_price=published,
        )
        self.contributors = tuple(records)
        self.timings = tuple(
            (
                float(row["issued_at_seconds"]),
                float(row["received_at_seconds"]),
                float(row["interval_seconds"]),
            )
            for row in records
        )
        if any(row.get("mpc_candidate") != primary.get("mpc_candidate") for row in records):
            self.pop("mpc_candidate", None)
        self.partial = self.minimum = self.maximum = None
        self.calibration_sources = [set(row) - {0} for row in source_ids]
        self.source_ids = source_ids
        self.primary = primary


def _priority(item):
    window, _ = item
    return window.issue, window.receipt


def _published_until(record, window, start):
    """Exclusive end of continuously published prices, starting at this decision."""
    flags = record.get("published_price", ())
    prices = record.get(CHANNELS[0], ())
    index = math.floor((start - window.start) / window.period)
    if index < 0:
        return start
    while (
        index < min(len(flags), len(prices)) and flags[index] is True and prices[index] is not None
    ):
        index += 1
    return max(start, window.start + index * window.period)


def _aligned(window):
    return window.start % BLOCK_SECONDS == 0 and window.period % BLOCK_SECONDS == 0


def _select(now, targets, candidates, read, last_publication):
    candidates = ((w, ref) for w, ref in candidates if w.receipt <= now)
    first = next(candidates, None)
    if first is None:
        return None
    window, ref = first
    primary = read(ref)
    until = now + BLOCK_SECONDS * HORIZON
    covers = (
        window.start <= now
        and all(
            until <= window.start + window.period * len(primary.get(key, ()))
            and None not in primary[key]
            for key in CHANNELS
        )
        and _published_until(primary, window, now) >= min(last_publication, until)
    )
    if covers and _aligned(window):
        return primary
    rows = [(window, primary)]
    if not covers:
        rows.extend((w, ref) for w, ref in candidates if w.start < until and w.end > now)
    # A revision can begin, expire or change inside a decision quarter. Select
    # at every such boundary before taking duration-weighted quarter means.
    cuts = []
    for w, _ in rows:
        if _aligned(w) or w.end <= now or w.start >= until:
            continue
        first = max(0, math.floor((now - w.start) / w.period) + 1)
        last = min(round((w.end - w.start) / w.period), math.ceil((until - w.start) / w.period) - 1)
        if first <= last:
            cuts.append(w.start + np.arange(first, last + 1) * w.period)
    edges = np.unique(np.concatenate([targets, [until], *cuts]))
    points = edges[:-1]
    fine = len(points) != len(targets)
    values = np.full((len(CHANNELS), len(points)), None, dtype=object)
    source_ids = np.zeros(values.shape, dtype=np.int32)
    published = np.zeros(len(points), dtype=bool)
    missing = np.ones(values.shape, dtype=bool)
    contributors = []
    for window, ref in rows:
        overlap = (points >= window.start) & (points < window.end)
        possible_publication = overlap & (points < window.published_end) & ~published
        if not (missing[:, overlap].any() or possible_publication.any()):
            continue
        record = read(ref)
        indices = np.floor((points - window.start) / window.period).astype(np.int64)
        source_id = len(contributors) + 1
        contributed = False
        for channel, key in enumerate(CHANNELS):
            series = record.get(key, ())
            needed = missing[channel] | possible_publication if channel == 0 else missing[channel]
            slots = np.flatnonzero(needed & (indices >= 0) & (indices < len(series)))
            for slot in slots:
                index = indices[slot]
                value = series[index]
                if value is None:
                    continue
                if channel == 0:
                    flags = record.get("published_price", ())
                    firm = index < len(flags) and flags[index] is True
                    if not (missing[channel, slot] or firm):
                        continue
                    published[slot] = firm
                values[channel, slot] = value
                missing[channel, slot] = False
                source_ids[channel, slot] = source_id
                contributed = True
        if contributed:
            contributors.append(record)
        if not missing.any() and published[points < last_publication].all():
            break
    if not fine and all(record is primary for record in contributors):
        return primary
    if fine:
        return _quarter_means(primary, targets, edges, values, published, contributors, source_ids)
    return JoinedForecast(
        primary, targets, values.tolist(), published.tolist(), contributors, source_ids
    )


def _quarter_means(primary, targets, edges, values, published, contributors, source_ids):
    count = len(targets)
    means = np.full((3, count), None, dtype=object)
    lower = np.full((3, count), np.nan)
    upper = np.full((3, count), np.nan)
    partial = np.zeros((3, count), dtype=bool)
    sources = np.zeros((3, count), dtype=np.int32)
    firm = np.zeros(count, dtype=bool)
    boundaries = np.searchsorted(edges, np.append(targets, edges[-1]))
    spans = np.diff(edges)
    clocks = [
        (
            float(row["issued_at_seconds"]),
            float(row["received_at_seconds"]),
            float(row["interval_seconds"]),
        )
        for row in contributors
    ]
    lookup = {timing: i + 1 for i, timing in enumerate(clocks)}
    used = [set(), set(), set()]
    for slot, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        for channel in range(3):
            ids = source_ids[channel, start:end]
            if not np.all(ids):
                partial[channel, slot] = np.any(ids)
                continue
            series = values[channel, start:end].astype(float)
            if not np.isfinite(series).all() or (channel and np.any(series < 0)):
                raise ValueError(f"Invalid forecast for {CHANNELS[channel]}")
            means[channel, slot] = float(np.average(series, weights=spans[start:end]))
            lower[channel, slot], upper[channel, slot] = series.min(), series.max()
            active = set(ids)
            used[channel].update(active)
            records = [clocks[i - 1] for i in active]
            # Summarise the least recent and coarsest information entering
            # this mean. A newer fragment cannot refresh the entire quarter.
            timing = (
                min(r[0] for r in records),
                min(r[1] for r in records),
                max(r[2] for r in records),
            )
            if timing not in lookup:
                clocks.append(timing)
                lookup[timing] = len(clocks)
            sources[channel, slot] = lookup[timing]
            if channel == 0:
                firm[slot] = published[start:end].all()
    result = JoinedForecast(primary, targets, means.tolist(), firm.tolist(), contributors, sources)
    result.timings = tuple(clocks)
    result.calibration_sources = used
    result.minimum, result.maximum, result.partial = lower, upper, partial
    return result


class IssuedForecastArchive:
    """Index offsets and expiry times; decode only revisions still needed for a decision."""

    def __init__(self, path):
        self.path = Path(path)
        self.file_version = None
        self.refresh()

    def refresh(self):
        with self.path.open("rb") as source:
            self._ensure_index(source)

    @staticmethod
    def _version(source):
        status = os.fstat(source.fileno())
        return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns

    def _ensure_index(self, source):
        version = self._version(source)
        if version == self.file_version:
            return
        entries = {}
        offset = 0
        for line in source:
            if line.strip():
                record = json.loads(line)
                window = DeliveryWindow.from_record(record)
                entries.setdefault(record["site"], bytearray()).extend(
                    _INDEX_FORMAT.pack(
                        window.issue,
                        window.receipt,
                        window.start,
                        window.period,
                        window.end,
                        window.published_end,
                        offset,
                            blake2b(line, digest_size=16).digest(),
                    )
                )
            offset += len(line)
        if self._version(source) != version:
            raise ValueError(f"Forecast archive changed during indexing: {self.path}")
        self.timelines = {}
        for site, packed in entries.items():
            rows = np.frombuffer(packed, dtype=_INDEX_DTYPE)
            rows.sort(order=("issue", "receipt", "offset"))
            self.timelines[site] = (
                rows,
                np.maximum.accumulate(rows["end"]),
                np.maximum.accumulate(rows["published_end"]),
            )

        self.latest = {}
        self.file_version = version

    @staticmethod
    def _index_entry(row):
        issue, receipt, start, period, end, published_end, offset, digest = row.tolist()
        return DeliveryWindow(issue, receipt, start, period, end, published_end), (offset, digest)

    def last_publication(self, site, now):
        if site not in self.timelines:
            return -math.inf
        rows, _, published_ends = self.timelines[site]
        stop = bisect_right(rows["issue"], now)
        return published_ends[stop - 1] if stop else -math.inf

    def candidates(self, site, now):
        if site not in self.timelines:
            return
        rows, ends, _ = self.timelines[site]
        stop = bisect_right(rows["issue"], now)
        active_start = bisect_right(ends, now, hi=stop)
        for i in range(stop - 1, active_start - 1, -1):
            yield self._index_entry(rows[i])
        # An expired delivery can still carry the initial calibration. Return
        # at most the newest such receipt, respecting out-of-order delivery.
        for i in range(active_start - 1, -1, -1):
            if rows[i]["receipt"] <= now:
                yield self._index_entry(rows[i])
                break

    def at(self, now):
        return select_deliveries(now, self, {})


def _targets(now):
    block = math.floor(now / BLOCK_SECONDS)
    targets = BLOCK_SECONDS * (block + np.arange(HORIZON + int(now % BLOCK_SECONDS != 0)))
    targets = targets.astype(float)
    targets[0] = now
    return targets


def project_single(record, now):
    if isinstance(record, JoinedForecast):
        return record
    window = DeliveryWindow.from_record(record)
    if _aligned(window) or window.receipt > now:
        return record
    return _select(now, _targets(now), [(window, record)], lambda ref: ref, window.published_end)


def select_deliveries(now, archive, live):
    targets = _targets(now)
    if archive is None:
        return _select_sites(now, targets, live, None, None)[0]
    # Each decision reads one file version. An in-place rewrite can change
    # the meaning of an offset after indexing, even on an open descriptor.
    for _ in range(2):
        with archive.path.open("rb") as source:
            version = archive._version(source)
            try:
                archive._ensure_index(source)
                result, cache = _select_sites(now, targets, live, archive, source)
            except _ArchiveChanged:
                # Filesystem timestamps can be identical for two short writes.
                archive.file_version = None
                continue
            except (ValueError, KeyError):
                if archive._version(source) == version:
                    raise
                continue
            if archive._version(source) == version:
                archive.latest = cache
                return result
    raise ValueError(f"Forecast archive changed repeatedly during selection: {archive.path}")


def _select_sites(now, targets, live, archive, source):
    result, cache = {}, {}
    sites = set(live)
    if archive:
        sites.update(archive.timelines)

    def read(ref):
        if isinstance(ref, Mapping):
            return ref
        offset, digest = ref
        if offset not in cache:
            source.seek(offset)
            line = source.readline()
            if blake2b(line, digest_size=16).digest() != digest:
                raise _ArchiveChanged(f"Forecast record at offset {offset} changed")
            row = archive.latest.get(offset)
            cache[offset] = json.loads(line) if row is None else row
        return cache[offset]

    for site in sites:
        candidates = sorted(reversed(live.get(site, ())), key=_priority, reverse=True)
        last_publication = max((w.published_end for w, _ in candidates), default=-math.inf)
        if archive:
            last_publication = max(last_publication, archive.last_publication(site, now))
            candidates = merge(
                candidates, archive.candidates(site, now), key=_priority, reverse=True
            )
        record = _select(now, targets, candidates, read, last_publication)
        if record is not None:
            result[site] = record
    return result, cache


class LiveForecasts:
    """Retain received, unexpired Predictor messages across observation frames."""

    def __init__(self):
        self.records = {}

    def at(self, now, archive, incoming):
        for site, record in incoming.items():
            if record.get("site") != site:
                raise ValueError(f"Forecast delivery does not identify its assigned site {site}")
            window = DeliveryWindow.from_record(record)
            if window.receipt <= now:
                versions = self.records.setdefault(site, [])
                if not any(w == window and row == record for w, row in reversed(versions)):
                    versions.append((window, deepcopy(record)))
        for site, versions in tuple(self.records.items()):
            # A usually complete rolling curve supersedes all older curves in
            # one pass. Sparse revisions are retained until their coverage ends.
            current, record = max(reversed(versions), key=_priority)
            complete_end = current.start + current.period * min(
                len(record.get(key, ())) for key in CHANNELS
            )
            complete = (
                current.start <= now
                and complete_end > now
                and all(None not in record[key] for key in CHANNELS)
            )
            firm_end = _published_until(record, current, now)
            retained = [
                (window, row)
                for window, row in versions
                if window.end > now
                and (
                    window is current
                    or not complete
                    or window.end > complete_end
                    or window.published_end > firm_end
                )
            ]
            if retained:
                self.records[site] = retained
            else:
                del self.records[site]
        return select_deliveries(now, archive, self.records)
