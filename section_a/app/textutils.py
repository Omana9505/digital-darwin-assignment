"""Text helpers shared by the agents and the MCP servers: digits, dates, names, Aadhaar redaction."""
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher

IST = timezone(timedelta(hours=5, minutes=30))
_DEV = str.maketrans("०१२३४५६७८९", "0123456789")


def norm_digits(s: str) -> str:
    """Devanagari digits -> ASCII digits."""
    return s.translate(_DEV)


# ---------------------------------------------------------------- Aadhaar (K07) ---------------------------------
_DIGIT_RUN = re.compile(r"\d[\d \-]*\d")
_AADHAAR_WORDS = ("aadhaar", "aadhar", "adhaar", "आधार", "uid")
_NOT_AADHAAR_WORDS = ("account", "a/c", "acct", "ifsc", "phone", "mobile", "tel", "खाता", "फोन", "मोबाइल",
                      "consumer", "meter", "policy", "uan", "pf no", "employee id", "emp id", "ref", "invoice",
                      "txn", "transaction", "bill no", "card no", "उपभोक्ता")


def _aadhaar_spans(line: str):
    """Yield (start, end) of 12-digit runs in a line that look like a full Aadhaar number."""
    low = line.lower()
    has_aadhaar_word = any(w in low for w in _AADHAAR_WORDS)
    has_other_word = any(w in low for w in _NOT_AADHAAR_WORDS)
    for m in _DIGIT_RUN.finditer(line):
        digits = re.sub(r"\D", "", m.group())
        if len(digits) == 12 and (has_aadhaar_word or not has_other_word):
            yield m.start(), m.end()


def has_unmasked_aadhaar(text: str) -> bool:
    for line in norm_digits(text).splitlines():
        if next(_aadhaar_spans(line), None) is not None:
            return True
    return False


def redact(text: str) -> str:
    """Replace full 12-digit Aadhaar numbers with a placeholder (applied before any text goes to an LLM)."""
    out = []
    for line in norm_digits(text).splitlines():
        for s, e in sorted(_aadhaar_spans(line), reverse=True):
            line = line[:s] + "[REDACTED-AADHAAR]" + line[e:]
        out.append(line)
    return "\n".join(out)


def scrub(s: str) -> str:
    """Last line of defence for outputs/traces: remove ANY 12-digit run."""
    s = norm_digits(s)
    return _DIGIT_RUN.sub(lambda m: "[REDACTED]" if len(re.sub(r"\D", "", m.group())) == 12 else m.group(), s)


def scrub_obj(o):
    if isinstance(o, str):
        return scrub(o)
    if isinstance(o, dict):
        return {k: scrub_obj(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [scrub_obj(v) for v in o]
    return o


# ---------------------------------------------------------------- dates ----------------------------------------
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9


def parse_date(s):
    """Parse the date formats seen in Indian documents. Day-first for numeric dates. Returns date or None."""
    if s is None:
        return None
    if isinstance(s, date) and not isinstance(s, datetime):
        return s
    s = norm_digits(str(s)).strip()
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        return _mk(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s)
    if m:
        return _mk(int(m[3]), int(m[2]), int(m[1]))
    m = re.search(r"(\d{1,2})(?:st|nd|rd|th)?[\s\-/,]+([A-Za-z]{3,9})\.?[\s\-/,]+(\d{4})", s)
    if m and m[2].lower() in _MONTHS:
        return _mk(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
    m = re.search(r"([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", s)
    if m and m[1].lower() in _MONTHS:
        return _mk(int(m[3]), _MONTHS[m[1].lower()], int(m[2]))
    return None


def _mk(y, mo, d):
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def parse_as_of(s):
    """as_of -> timezone-aware datetime (IST if no zone). Missing/invalid -> now (IST)."""
    if s:
        try:
            dt = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=IST)
        except ValueError:
            pass
    return datetime.now(IST)


def parse_iso_dt(s, tz):
    """ISO date or datetime string from the database -> aware datetime (or None)."""
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    except ValueError:
        d = parse_date(s)
        return datetime(d.year, d.month, d.day, tzinfo=tz) if d else None
    return dt if dt.tzinfo else dt.replace(tzinfo=tz)


# ---------------------------------------------------------------- names ----------------------------------------
_TITLES = {"mr", "mrs", "ms", "miss", "shri", "shree", "smt", "sri", "dr", "kumari", "km", "shrimati", "sh"}


def name_tokens(s: str):
    s = unicodedata.normalize("NFKD", s or "").lower()
    s = "".join(c for c in s if not unicodedata.combining(c) or c == "\u094d")
    toks = re.findall(r"[^\W\d_]+", s)
    return [t for t in toks if t not in _TITLES]


def name_score(a: str, b: str) -> float:
    """0..1 similarity: order-insensitive, tolerant to small typos and to a dropped middle name."""
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return 0.0
    s1 = SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    s2 = SequenceMatcher(None, " ".join(ta), " ".join(tb)).ratio()
    score = max(s1, s2)
    short, long_ = sorted([set(ta), set(tb)], key=len)
    if len(short) >= 2 and short <= long_:
        score = max(score, 0.9)
    return round(score, 4)


def words(s: str, n: int) -> str:
    w = s.split()
    return s if len(w) <= n else " ".join(w[:n])
