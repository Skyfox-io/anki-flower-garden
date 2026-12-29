"""Anki Flower Garden: the garden file (docs/overview.md §1, §8).

Lives in the *profile folder* (``<profile>/garden/``), never in the add-on
folder or its config, so it survives add-on updates and reinstalls.

- ``state.json``     epoch, the term's two dates, the day last observed, the
                     strip's return beat, and what each surface last showed.
- ``journal.jsonl``  one line per observed day, oldest first.

Every write replaces the file atomically. A file that cannot be read is renamed
aside (``*.bad-<time>``), never deleted. Whatever the files hold, reading them
raises nothing but ``OSError``. No anki or aqt imports.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import date as _date
from pathlib import Path
from typing import Any, List, Optional, Sequence, TextIO, Tuple, Union

from .term import GARDEN_WEEKS, Term, standard, usable_end

SCHEMA_VERSION = 2  # 1 was the Meadow

JOURNAL_KEYS = (
    "date", "due", "done", "c", "G", "week", "K", "rain", "overcast", "streak",
    "mercy",
)

_TAIL_BYTES = 4096  # enough for the last few journal lines


def number(value: Any, default: float = 0.0) -> float:
    """``value`` as a finite float, or ``default``."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        with contextlib.suppress(OverflowError):  # an integer beyond any float
            if math.isfinite(value):
                return float(value)
    return default


def _within(value: Any, most: float) -> float:
    return min(most, max(0.0, number(value)))


def iso_date(value: Any) -> Optional[_date]:
    """``value`` as a date, or None. Only YYYY-MM-DD, because dates are compared
    as text, and only years in which this garden can have been kept."""
    try:
        day = _date.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return day if 2000 <= day.year < 2200 and day.isoformat() == value else None


@dataclass
class GardenFile:
    """Contents of state.json."""

    version: int = SCHEMA_VERSION
    epoch: Optional[str] = None  # install day, ISO date
    term_start: Optional[str] = None  # the dates that set the garden week, ISO
    term_end: Optional[str] = None
    day: Optional[str] = None  # the Anki day last observed, ISO date
    day_ends: float = 0.0  # when that day ends, epoch seconds
    shown: float = 0.0  # the level the strip last showed on ``day``
    event: Optional[dict] = None  # the return beat of ``day``
    seen_watered: float = 0.0  # what the window last showed on ``day``
    seen_week: float = 0.0  # what the window last showed, ever

    @classmethod
    def from_json(cls, data: dict) -> "GardenFile":
        """Read what is recognisable and ignore the rest.

        JUDGMENT: a Meadow file keeps its epoch (it was called ``epoch_date``),
        so that garden opens at the week of its age, not at week 0. "New garden"
        starts over.
        """
        epoch = iso_date(data.get("epoch")) or iso_date(data.get("epoch_date"))
        start, end = iso_date(data.get("term_start")), iso_date(data.get("term_end"))
        day = iso_date(data.get("day"))
        return cls(
            epoch=epoch.isoformat() if epoch else None,
            term_start=start.isoformat() if start else None,
            term_end=end.isoformat() if end else None,
            day=day.isoformat() if day else None,
            day_ends=max(0.0, number(data.get("day_ends"))),
            shown=_within(data.get("shown"), 1.0),
            event=_event(data.get("event")),
            seen_watered=_within(data.get("seen_watered"), 1.0),
            seen_week=_within(data.get("seen_week"), float(GARDEN_WEEKS)),
        )

    @property
    def term(self) -> Optional[Term]:
        """The garden's dates, or None if it has none yet. A garden from before
        there were terms has sixteen weeks from the day it began."""
        start = iso_date(self.term_start) or iso_date(self.epoch)
        end = iso_date(self.term_end)
        if start is None:
            return None
        return Term(start, end) if usable_end(end, start) else standard(start)

    def take(self, term: Term, today: _date) -> None:
        """Have these dates from now on. What the window has shown counts up to
        the new week only, or later growth would go unseen until it had passed
        the old one."""
        dates = (term.start.isoformat(), term.end.isoformat())
        if dates != (self.term_start, self.term_end):
            self.term_start, self.term_end = dates
            self.seen_week = min(self.seen_week, term.week(today))


def _event(raw: Any) -> Optional[dict]:
    if not isinstance(raw, dict) or "from" not in raw or "to" not in raw:
        return None
    since = number(raw.get("since"), -1.0)
    return {
        "from": _within(raw["from"], 1.0),
        "to": _within(raw["to"], 1.0),
        "since": None if since < 0 else since,
    }


def _parse(raw: bytes) -> Optional[dict]:
    """A JSON object, or None if it is anything else."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):  # bad UTF-8, bad JSON, absurd nesting
        return None
    return data if isinstance(data, dict) else None


def _replace(source: Union[str, Path], target: Path) -> None:
    """``os.replace``, which on Windows fails while a virus scanner or a backup
    has the file open. That lasts a moment, so try again for a tenth of a
    second."""
    for wait in (0.01, 0.03, 0.06):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            time.sleep(wait)
    os.replace(source, target)


def _put_back(source: Path, target: Path) -> None:
    try:
        _replace(source, target)
    except OSError:
        with contextlib.suppress(OSError):
            shutil.copy2(source, target)


def _create(path: Path) -> TextIO:
    """A new file to write to.

    Not ``tempfile.mkstemp``: where Windows does not allow new files in the
    folder, older Pythons (3.9 and 3.13.5, which came with Anki) take that for a
    name that is in use and try others, practically for ever.
    """
    return open(path, "x", encoding="utf-8")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write a temp file in the same folder, fsync, then replace: a crash
    leaves the old file or the new one, never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}-{uuid.uuid4().hex}.tmp")
    try:
        with _create(tmp) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _free_path(path: Path) -> Path:
    """``path``, or ``path-2``, ``path-3``... if it is taken."""
    candidate, n = path, 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}-{n}")
        n += 1
    return candidate


def _parse_line(raw: bytes) -> Optional[dict]:
    """A journal line, or None if it is not a record with a usable date."""
    record = _parse(raw)
    if record is None or iso_date(record.get("date")) is None:
        return None
    try:
        json.dumps(record)  # it is written back with the others
    except (ValueError, RecursionError):
        return None
    return record


def _newest(records: List[dict], day: Optional[str] = None) -> Optional[dict]:
    """The last of ``records``, or the last one not after ``day``."""
    for record in reversed(records):
        if day is None or record["date"] <= day:
            return record
    return None


class GardenStore:
    """Reads and writes the garden inside a caller-provided profile folder."""

    def __init__(self, profile_dir: Union[str, Path]) -> None:
        self.garden_dir = Path(profile_dir) / "garden"
        self.state_path = self.garden_dir / "state.json"
        self.journal_path = self.garden_dir / "journal.jsonl"

    # -- state.json --------------------------------------------------------

    def load(self, keep_bad: bool = True) -> GardenFile:
        """The garden file; a missing or unreadable one gives a fresh garden.

        An unreadable file is renamed aside unless ``keep_bad`` is False (for
        callers that must not touch the disk). An ``OSError`` is not
        corruption and is raised.
        """
        try:
            raw = self.state_path.read_bytes()
        except FileNotFoundError:
            return GardenFile()
        data = _parse(raw)
        if data is not None:
            return GardenFile.from_json(data)
        if keep_bad:
            _replace(self.state_path, self._bad_path(self.state_path))
        return GardenFile()

    def save(self, garden: GardenFile) -> None:
        _atomic_write_text(
            self.state_path, json.dumps(asdict(garden), indent=2) + "\n"
        )

    # -- journal.jsonl -----------------------------------------------------

    def read_journal(self) -> List[dict]:
        """Every readable record, oldest first."""
        return self._read_journal()[0]

    def _read_journal(self) -> Tuple[List[dict], bool]:
        try:
            raw = self.journal_path.read_bytes()
        except FileNotFoundError:
            return [], False
        by_date = {}
        damaged = False
        for line in raw.splitlines():
            if not line.strip():
                continue
            record = _parse_line(line)
            if record is None:
                damaged = True
            else:
                by_date[record["date"]] = record
        return [by_date[d] for d in sorted(by_date)], damaged

    def last_record(self, day: Optional[str] = None) -> Optional[dict]:
        """The newest record, read from the end of the file: this is what the
        deck screen draws from, so it must not depend on the file's length.

        With ``day``, the newest one not after that date if there is one. Later
        lines exist when the rollover hour or the computer's clock moved back.
        """
        try:
            with open(self.journal_path, "rb") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(0, size - _TAIL_BYTES))
                lines = f.read().splitlines()
        except FileNotFoundError:
            return None
        if size > _TAIL_BYTES:
            lines = lines[1:]  # may start in the middle of a record
        records = [r for r in map(_parse_line, lines) if r is not None]
        found = _newest(records, day)
        if found is None and size > _TAIL_BYTES:
            records = self.read_journal()
            found = _newest(records, day)
        return found or _newest(records)

    def record_days(self, records: Sequence[dict]) -> None:
        """Replace the record of each date, or add it. Unchanged: no write."""
        for record in records:
            missing = [k for k in JOURNAL_KEYS if k not in record]
            if missing:
                raise ValueError(f"journal record missing keys: {missing}")
        journal, damaged = self._read_journal()
        by_date = {r["date"]: r for r in journal}
        if all(by_date.get(r["date"]) == r for r in records) and not damaged:
            return
        if damaged:
            shutil.copy2(self.journal_path, self._bad_path(self.journal_path))
        by_date.update((r["date"], r) for r in records)
        _atomic_write_text(
            self.journal_path,
            "".join(json.dumps(by_date[d]) + "\n" for d in sorted(by_date)),
        )

    # -- both --------------------------------------------------------------

    def archive(self, on: _date) -> Optional[Path]:
        """Move the current garden into ``archive-<date>/``. Nothing is ever
        deleted. Returns the folder, or None if there was nothing to move.

        If a move fails, what was moved is put back and the error raised. The
        journal goes last: it can rebuild the garden without state.json, but
        not the other way round.
        """
        present = [p for p in (self.state_path, self.journal_path) if p.exists()]
        if not present:
            return None
        target = _free_path(self.garden_dir / f"archive-{on.isoformat()}")
        target.mkdir()
        moved: List[Path] = []
        try:
            for path in present:
                _replace(path, target / path.name)
                moved.append(path)
        except OSError:
            for path in moved:
                _put_back(target / path.name, path)
            with contextlib.suppress(OSError):
                target.rmdir()
            raise
        return target

    @staticmethod
    def _bad_path(path: Path) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return _free_path(path.with_name(f"{path.name}.bad-{stamp}"))
