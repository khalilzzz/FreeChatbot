"""Pure text-cleaning functions for the assistance.free.fr dump.

Issues found during the data audit:
- HTML entities left over (&lt;, &amp;).
- Words glued together when HTML was stripped ("FreeboxVotre", "tabletteDepuis").
- Numbered steps flattened on one line ("Étape 1 ... Étape 2 ...").
- Non-breaking spaces and stray whitespace.
- RT titles start with an emoji and an "RTnnn -" prefix.
"""

import html
import re

# Real product names in CamelCase that must NOT be split.
CAMEL_CASE_WHITELIST = (
    "FreePlugs",
    "FreePlug",
    "FreeStore",
    "GameTree",
    "AirPlay",
    "AirMedia",
    "InfoMusic",
    "SeedBox",
    "StandAlone",
    "TrueKey",
    "PlayStore",
    "PlayStation",
    "WhatsApp",
    "ProXad",
    "YouTube",
    "LinkedIn",
    "TikTok",
    "MyCanal",
    "PostgreSQL",
)
_WHITELIST_RE = re.compile("|".join(CAMEL_CASE_WHITELIST))

# A lowercase letter directly followed by a capitalised word: a likely glue point.
_GLUE_RE = re.compile(r"(?<=[a-zà-ÿ])(?=[A-ZÀ-Ý][a-zà-ÿ])")
_STEP_RE = re.compile(r"[ \t]*(Étape \d+)")
_SPACES_RE = re.compile(r"[ \t]+")
_RT_TITLE_RE = re.compile(r"^(RT\s?\d+)\s*[-–:]\s*(.*)$")


def unglue_words(text: str) -> str:
    """Insert a newline where two words were glued ("FreeboxVotre" -> "Freebox\\nVotre").

    A split happens only when the left fragment has at least 3 letters (so "McAfee" or
    "WiFi" are kept) and the position is not inside a whitelisted product name.
    """
    protected = [m.span() for m in _WHITELIST_RE.finditer(text)]
    out: list[str] = []
    last = 0
    for m in _GLUE_RE.finditer(text):
        pos = m.start()
        if any(start < pos < end for start, end in protected):
            continue
        word_start = max(text.rfind(c, 0, pos) for c in " \n\t") + 1
        if pos - max(word_start, last) < 3:
            continue
        out.append(text[last:pos])
        last = pos
    out.append(text[last:])
    return "\n".join(out)


def clean_text(text: str | None, article_body: bool = False) -> str:
    """Normalise one text field. Returns "" for missing values.

    `article_body=True` also repairs HTML-stripping damage (glued words, flattened steps).
    Only article bodies need it: titles and RT answers are already well formatted.
    """
    if not text:
        return ""
    text = html.unescape(text).replace("\xa0", " ")
    if article_body:
        text = unglue_words(text)
        text = _STEP_RE.sub(r"\n\1", text)  # one step per line
    lines = (_SPACES_RE.sub(" ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def parse_rt_title(raw: str) -> tuple[str | None, str]:
    """Split an RT title into (rt_number, title).

    "📝 RT268 - ADSL Jamais synchro"   -> ("RT268", "ADSL Jamais synchro")
    "📝 [Mobile] Régler une facture"   -> (None, "[Mobile] Régler une facture")
    """
    title = clean_text(raw)
    title = re.sub(r"^[^\w\[]+", "", title)  # drop the leading emoji / spaces
    m = _RT_TITLE_RE.match(title)
    if m:
        return m.group(1).replace(" ", ""), m.group(2).strip()
    return None, title


def split_tags(raw: str | None) -> list[str]:
    """'Freebox Pop, Installation' -> ['Freebox Pop', 'Installation']."""
    return [t.strip() for t in (raw or "").split(",") if t.strip()]
