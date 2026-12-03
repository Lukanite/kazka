"""
Time cues for recall: phrases like "last week", "yesterday" or "in March"
turned into a time window, so memories from then score higher.

This runs on every user turn, before the reply, so it's a handful of
regular expressions rather than a date-parsing library: no phrase list is
complete, but the common ones cost microseconds. Only the past is looked
for: recall is about what already happened.
"""

import re
from datetime import datetime, timedelta
from typing import Optional, Tuple

Window = Tuple[datetime, datetime]

MONTHS = {name: i for i, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"), start=1)}
MONTHS.update({name[:3]: i for name, i in list(MONTHS.items())})
MONTHS["sept"] = 9

WEEKDAYS = {name: i for i, name in enumerate(
    ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"))}

NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
           "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
           "a couple of": 2, "couple of": 2, "a few": 3, "few": 3}

_NUMBER = r"(\d+|a couple of|couple of|a few|few|an|a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_MONTH = r"(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")"
_WEEKDAY = r"(" + "|".join(WEEKDAYS) + r")s?"

_AGO = re.compile(_NUMBER + r"\s+(day|week|month|year)s?\s+ago\b")
_LAST_UNIT = re.compile(r"\b(last|this|past)\s+(week|month|year|weekend)\b")
_MONTH_CUE = re.compile(r"\b(?:in|last|this|since|during|back in|from)\s+" + _MONTH + r"\b")
_MONTH_DAY = re.compile(r"\b" + _MONTH + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b")
_WEEKDAY_CUE = re.compile(r"\b(?:on|last|this|that)\s+" + _WEEKDAY + r"\b")
_HOLIDAY = re.compile(r"\b(christmas|xmas|new year'?s?(?: eve)?|halloween|valentine'?s(?: day)?)\b")


def _day(d: datetime) -> datetime:
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def _end_of_day(d: datetime) -> datetime:
    return _day(d) + timedelta(days=1) - timedelta(microseconds=1)


def _month_window(year: int, month: int) -> Window:
    start = datetime(year, month, 1)
    end = datetime(year + (month == 12), month % 12 + 1, 1) - timedelta(microseconds=1)
    return start, end


def _latest_month(month: int, now: datetime, last: bool = False) -> Window:
    """The most recent such month (this one counts unless 'last' was said)."""
    year = now.year if month < now.month or (month == now.month and not last) else now.year - 1
    return _month_window(year, month)


def _latest_date(month: int, day: int, now: datetime) -> Optional[datetime]:
    for year in (now.year, now.year - 1):
        try:
            when = datetime(year, month, day)
        except ValueError:
            return None
        if when <= now:
            return when
    return None


def parse_time_window(text: str, now: Optional[datetime] = None) -> Optional[Window]:
    """
    The past time window a phrase in the text points to, or None.

    Windows are naive local times. The first cue found wins, checked from
    the most specific kind to the least.
    """
    if not text:
        return None
    now = now or datetime.now()
    if now.tzinfo is not None:
        now = now.astimezone().replace(tzinfo=None)
    t = text.lower().replace("’", "'")
    today = _day(now)

    if re.search(r"\bday before yesterday\b", t):
        d = today - timedelta(days=2)
        return d, _end_of_day(d)
    if re.search(r"\b(yesterday|last night)\b", t):
        d = today - timedelta(days=1)
        return d, _end_of_day(d)
    if re.search(r"\b(this morning|this afternoon|this evening|earlier today|today|tonight)\b", t):
        return today, now

    match = _AGO.search(t)
    if match:
        n = NUMBERS.get(match.group(1))
        n = n if n is not None else int(match.group(1))
        unit = match.group(2)
        if unit == "day":
            d = today - timedelta(days=n)
            return d, _end_of_day(d)
        if unit == "week":
            centre = today - timedelta(weeks=n)
            return centre - timedelta(days=4), _end_of_day(centre + timedelta(days=3))
        if unit == "month":
            centre = today - timedelta(days=30 * n)
            return centre - timedelta(days=15), _end_of_day(centre + timedelta(days=15))
        centre = today - timedelta(days=365 * n)
        return centre - timedelta(days=90), _end_of_day(centre + timedelta(days=90))

    match = _MONTH_DAY.search(t)
    # "may 5" only after on/in, so "you may 2 times" isn't a date
    if match and (match.group(1) != "may" or re.search(r"\b(?:on|in)\s+may\s+\d", t)):
        when = _latest_date(MONTHS[match.group(1)], int(match.group(2)), now)
        if when:
            return when, _end_of_day(when)

    match = _HOLIDAY.search(t)
    if match:
        name = match.group(1)
        if name in ("christmas", "xmas"):
            month, first, last = 12, 20, 27
        elif name.startswith("new year"):
            month, first, last = 12, 28, 31
        elif name == "halloween":
            month, first, last = 10, 29, 31
        else:
            month, first, last = 2, 13, 15
        start = _latest_date(month, first, now) or datetime(now.year - 1, month, first)
        end = start.replace(day=last)
        if name.startswith("new year"):
            end = datetime(start.year + 1, 1, 2)
        return start, _end_of_day(end)

    match = _WEEKDAY_CUE.search(t)
    if match:
        target = WEEKDAYS[match.group(1)]
        back = (now.weekday() - target) % 7
        if back == 0 and t[match.start():].startswith("last"):
            back = 7
        d = today - timedelta(days=back)
        return d, _end_of_day(d)

    match = _LAST_UNIT.search(t)
    if match:
        which, unit = match.groups()
        monday = today - timedelta(days=now.weekday())
        if unit == "week":
            if which == "this":
                return monday, now
            if which == "past":
                return today - timedelta(days=7), now
            return monday - timedelta(days=7), _end_of_day(monday - timedelta(days=1))
        if unit == "weekend":
            saturday = monday - timedelta(days=2) if which != "this" or now.weekday() < 5 \
                else monday + timedelta(days=5)
            return saturday, _end_of_day(saturday + timedelta(days=1))
        if unit == "month":
            if which == "this":
                return today.replace(day=1), now
            if which == "past":
                return today - timedelta(days=30), now
            month = now.month - 1 or 12
            return _month_window(now.year - (now.month == 1), month)
        if which == "this":
            return datetime(now.year, 1, 1), now
        if which == "past":
            return today - timedelta(days=365), now
        return datetime(now.year - 1, 1, 1), datetime(now.year, 1, 1) - timedelta(microseconds=1)

    match = _MONTH_CUE.search(t)
    if match:
        month = MONTHS[match.group(1)]
        return _latest_month(month, now, last=t[match.start():].startswith("last"))

    return None


def in_window(timestamp: Optional[str], window: Window) -> bool:
    """Whether an ISO timestamp falls inside a window (naive local times)."""
    if not timestamp:
        return False
    try:
        when = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        return False
    if when.tzinfo is not None:
        when = when.astimezone().replace(tzinfo=None)
    return window[0] <= when <= window[1]
