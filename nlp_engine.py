"""
nlp_engine.py - ConceptLens AI backend (100% local, zero API keys)

Everything here runs offline using only:
  * Python's built-in `re`, `math`, `html`, `collections`
  * scikit-learn  (TF-IDF + cosine similarity)
  * pypdf         (PDF text extraction)

No NLTK corpora, no downloads, no network calls - so the app cannot crash
because of quotas, API keys or a flaky connection while judges test it.

Main entry point: `StudyEngine(text, title)`
    .summary()              -> extractive summary (TF-IDF centroid sentence ranking)
    .concepts               -> key terms + context definitions
    .filter_concepts(q, t)  -> keyword / topic-chip filtering of concepts
    .questions              -> auto-generated viva / exam questions
    .grade(answer, q)       -> semantic grading (cosine + key-term overlap) with
                               confidence, score breakdown and highlighted evidence
    .search(query)          -> context-aware document Q&A with relevance %, confidence,
                               key-sentence snippet and matched-term evidence
    .answer(query)          -> one direct extractive answer + supporting passages

Module helpers: `compact_number` (50.2k), `speakable` (clean text for browser TTS),
`latest_attempts`, `build_session_report` (Markdown / HTML study-session export).
"""
from __future__ import annotations

import html
import io
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
MIN_WORDS = 50                 # below this the notes are too short to analyse
MAX_CHARS = 400_000            # hard cap so huge PDFs cannot freeze the app

# Self-contained English stop-word list (no NLTK download needed).
STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren't as at be because been before being
below between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down
during each few for from further had hadn't has hasn't have haven't having he her here hers herself him
himself his how however i if in into is isn't it its it's itself just let's like me more most mustn't my
myself no nor not now of off on once only or other ought our ours ourselves out over own same shan't she
should shouldn't so some such than that the their theirs them themselves then there these they this those
through to too under until up upon very was wasn't we were weren't what when where which while who whom
why will with won't would wouldn't you your yours yourself yourselves
also among around away back become becomes became within without whether whose etc eg ie via per
one two three four first second third many much every either neither often usually sometimes
may might must shall yet still even ever never always already rather quite really almost
s t d ll m re ve plus minus times
""".split())

# Very common "academic filler" words: allowed as concepts only when nothing better exists.
_GENERIC_RAW = """
model models data example examples value values number numbers case cases way ways use used using
result results approach type types different important process set sets thing things time
make makes made take takes taken give gives given find finds found tend tends lead leads
call called calls know known part parts case point points many common general single simple
whole portion proportion step steps kind kinds report reports time times level
predict predicts predicted predicting calculate calculated calculates divide divided divides
perform performs performance measure measures measured measuring correct correctly incorrectly
better worse high higher low lower large small big new real world class classes
"""

# Words that trigger a "definition" bonus when they directly follow a term.
_DEF_AFTER = re.compile(
    r"^\s*(?:\([^)]{1,40}\)\s*)?(?:,\s*[^,]{1,40},\s*)?"
    r"(?:is|are|refers? to|means?|measures?|represents?|describes?|denotes?|"
    r"quantif(?:y|ies)|summari[sz]es|occurs?|happens?|tells|plots?|"
    r"can be defined)\b",
    re.I,
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+")                  # matching tokens (hyphens split)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")  # display words (hyphens kept)
_BULLET_RE = re.compile(r"^\s*(?:[-\u2022*\u25aa\u25cf\u25e6]|\d+[.)])\s+")
_BULLET_ONLY_RE = re.compile(r"^\s*[-\u2022*\u25aa\u25cf\u25e6]\s+")
_ABBREVIATIONS = ["e.g.", "i.e.", "vs.", "etc.", "fig.", "eq.", "approx.", "dr.", "mr.", "mrs.", "no."]


# --------------------------------------------------------------------------- #
# Text utilities (self-contained tokenizer + light stemmer)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def stem(word: str) -> str:
    """A tiny suffix-stripping stemmer so 'metrics'/'metric' and 'evaluated'/'evaluate' match."""
    w = word.lower()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ing") and len(w) > 5:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
            w = w[:-1]
    elif w.endswith("es") and len(w) > 4 and (w[-3] in "sxz" or w.endswith(("ches", "shes"))):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def match_tokens(text: str) -> List[str]:
    """Lower-case, stop-word-free, stemmed tokens. Used by every TF-IDF vectorizer."""
    return [stem(t) for t in (m.lower() for m in _TOKEN_RE.findall(text or "")) if t not in STOPWORDS]


GENERIC_STEMS = frozenset(stem(w) for w in _GENERIC_RAW.split())


def clean_text(raw: str) -> str:
    """Normalise special characters, odd whitespace and PDF artefacts."""
    if not raw:
        return ""
    t = raw.replace("\r\n", "\n").replace("\r", "\n")
    table = {
        "\u00a0": " ", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": " - ", "\u2212": "-", "\u2026": "...", "\ufb01": "fi", "\ufb02": "fl",
        "\u200b": "", "\ufeff": "", "\t": " ",
    }
    t = t.translate({ord(k): v for k, v in table.items()})
    t = re.sub(r"-\n(?=[a-z])", "", t)                    # PDF line-break hyphenation
    t = "".join(ch for ch in t if ch == "\n" or ch.isprintable())
    t = re.sub(r"[ ]{2,}", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def decode_bytes(data: bytes) -> str:
    """Decode an uploaded .txt file safely."""
    for enc in ("utf-8-sig", "utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="ignore")


# --------------------------------------------------------------------------- #
# Boilerplate / OCR clean-up, quality filters and smart titles
# --------------------------------------------------------------------------- #
PRONOUN_START = frozenset(
    "it its they them their this that these those he she him her we us there such which what who whom "
    "also however thus hence then so but and or".split())

# Generic filler words / adverbs that must never be shown as "concepts" or "missing keywords".
JUNK_WORDS = frozenset("""
somehow previously belongs belong belonged chapter chapters lecture lectures section sections idea ideas example
examples note notes figure figures fig page pages introduction summary exercise exercises handout slide slides topic
topics today basically generally typically usually simply actually really certainly clearly obviously mainly mostly
nearly merely hence thus therefore moreover furthermore otherwise certain particular various several following above
below earlier later next previous follows followed another something anything everything someone anyone consider
considered called given gives overview represents represent describes describe stands stand holds hold supports support easy hard simple useful main common agenda recap reading readings reference references etc eg ie
""".split())
FILLER_TITLES = frozenset(
    "idea ideas example examples note notes summary introduction overview exercise exercises recap agenda "
    "figure table contents chapter lecture handout reading references reference".split())
JUNK_STEMS = frozenset(stem(w) for w in JUNK_WORDS)
_LY_OK = frozenset("assembly family supply apply reply early only anomaly monopoly multiply imply rely ally italy "
                   "butterfly bully jelly belly rally tally ally homily".split())

_COPYRIGHT_RE = re.compile(r"©|\(c\)\s*(?:19|20)?\d{0,2}\s*copyright|copyright|all rights reserved", re.I)
_SOCIAL_RE = re.compile(
    r"whats\s?app|facebook|twitter|instagram|youtube|telegram|linkedin|tiktok|snapchat|\bt\.me/|\bwa\.me/|"
    r"https?://|\bwww\.|\b[\w.+-]+@[\w-]+\.[\w.]+\b|follow us|like our page", re.I)
_LECTURE_LINE_RE = re.compile(r"^\s*(?:lecture|lec\.?|handout)\s*(?:no\.?|number|#)?\s*[-:]?\s*\d+\b.{0,45}$", re.I)
_LECTURE_INLINE_RE = re.compile(r"\b(?:lecture|lec\.?|handout)\s*(?:no\.?|number|#)\s*\d+\b\s*[-:]?\s*", re.I)
_PAGE_LINE_RE = re.compile(r"^\s*(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|-?\s*\d{1,4}\s*-?)\s*$", re.I)
_SECTION_NUM_RE = re.compile(r"^\s*\d+(?:\.\d+)+\.?\s*$")
_TOC_HEAD_RE = re.compile(r"^\s*(?:table\s+of\s+)?contents?\s*:?\s*$", re.I)
_TOC_DOTS_RE = re.compile(r"(?:\.\s?){4,}|(?:\u2026\s?){2,}")
_TOC_NUM_RE = re.compile(r"^\s*\d+(?:\.\d+)+\s+\S.{2,90}?\s+\d{1,4}\s*$")
_VU_RE = re.compile(r"virtual\s+university", re.I)
_BROKEN_RE = re.compile(
    r"\b[a-z]{3,}(?:in|re|ize|ise|at|ate|e|r|t|n|l|m)\s+[sgd]\b(?![\w'.-])|\b[a-z]{3,}in\s+g\b|\b[a-z]{3,}\s+g\b(?![\w'.-])")


def is_toc_line(s: str) -> bool:
    """Table-of-contents / index lines: dot leaders, 'Table of Contents', '4.8 Semantic networks 97'."""
    s = s or ""
    return bool(_TOC_DOTS_RE.search(s) or _TOC_HEAD_RE.match(s) or _TOC_NUM_RE.match(s))


def has_broken_words(s: str) -> bool:
    """Heuristic for OCR/PDF split words such as 'solve s' or 'headin g'."""
    return bool(_BROKEN_RE.search(s or ""))


def repair_split_words(text: str) -> str:
    """Re-join 'solve s' -> 'solves' when the joined word appears elsewhere in the document."""
    vocab = Counter(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))

    def repl(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if right.lower() in ("a", "i"):
            return m.group(0)
        merged = (left + right).lower()
        return left + right if vocab.get(merged, 0) >= 1 else m.group(0)

    return re.sub(r"\b([A-Za-z]{3,}) ([a-z])\b(?![\w'-])", repl, text)


def strip_boilerplate(text: str) -> str:
    """
    Remove copyright / social-media / page-header / 'Lecture No. X' / table-of-contents noise that PDF handouts
    carry, so it can never leak into the summary, concepts, questions or search results.
    """
    lines = [ln.rstrip() for ln in (text or "").split("\n")]
    norm_counts: Counter = Counter()
    for ln in lines:
        s = ln.strip()
        if 3 < len(s) <= 90 and s[-1] not in ".!?:;" and not _BULLET_RE.match(s):
            norm_counts[re.sub(r"\d+", "#", s.lower())] += 1

    kept: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            kept.append("")
            continue
        if _COPYRIGHT_RE.search(s) or _SOCIAL_RE.search(s):
            continue
        if _VU_RE.search(s) and len(s) <= 90:
            continue
        if _LECTURE_LINE_RE.match(s) and len(s) <= 70:
            continue
        if _PAGE_LINE_RE.match(s) or _SECTION_NUM_RE.match(s) or is_toc_line(s):
            continue
        key = re.sub(r"\d+", "#", s.lower())
        if norm_counts.get(key, 0) >= 4 or (norm_counts.get(key, 0) >= 3 and re.search(r"\d", s)):
            continue                                            # running header / footer
        kept.append(_LECTURE_INLINE_RE.sub("", ln))
    out = "\n".join(kept)
    out = repair_split_words(out)
    out = re.sub(r"[ ]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def is_well_formed(s: str) -> bool:
    """A sentence that can stand on its own as a definition (no fragments, no dangling pronoun opener)."""
    s = (s or "").strip()
    words = s.split()
    if len(words) < 2 or len(words) > 70:
        return False
    first = re.sub(r"[^a-z]", "", words[0].lower())
    if first in PRONOUN_START:
        return False
    if not (s[0].isupper() or s[0].isdigit()):
        return False
    if has_broken_words(s) or is_toc_line(s) or _SOCIAL_RE.search(s):
        return False
    if s.endswith(":"):
        return True
    return len(words) >= 6 and s[-1] in ".!?"


def _is_plural_term(term: str) -> bool:
    last = (term or "").split()[-1].lower() if (term or "").split() else ""
    if last in {"analysis", "bias", "class", "process", "status", "loss", "basis", "axis", "hypothesis", "series",
                "mass", "gas", "lens", "corpus", "focus", "bonus", "canvas"}:
        return False
    return len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is"))


def _is_adverb(low: str) -> bool:
    return len(low) > 5 and low.endswith("ly") and low not in _LY_OK


def is_junk_word(word: str) -> bool:
    low = (word or "").lower()
    return low in JUNK_WORDS or _is_adverb(low) or low.isdigit() or len(low) < 2


def clean_terms(terms) -> List[str]:
    """Drop filler words / adverbs / duplicates from a list of keyword strings (missing-concept tags etc.)."""
    seen, out = set(), []
    for t in terms or []:
        t = str(t).strip()
        parts = re.findall(r"[A-Za-z][A-Za-z0-9-]*", t)
        if not parts or all(is_junk_word(p) for p in parts):
            continue
        k = t.lower()
        if k in seen:
            continue
        seen.add(k)
        out.append(t)
    return out


_TITLE_SMALL = frozenset("and or of the in on for to a an vs with at by".split())
_TITLE_PLAIN = frozenset("week unit part chapter lecture lec topic module day class lesson session section ch".split())


def smart_title(name: str) -> str:
    """'cs607_handout' -> 'CS607 Handout'  (keeps course codes / acronyms upper-case instead of 'Cs607')."""
    s = re.sub(r"[_]+", " ", name or "")
    s = re.sub(r"\s*-\s*", " - ", s) if " - " in s else s.replace("-", " ")
    out = []
    for i, w in enumerate(s.split()):
        low = w.lower()
        if re.fullmatch(r"[A-Za-z]{2,5}\d{2,4}[A-Za-z]?", w) and low.rstrip("0123456789abcdefghijklmnopqrstuvwxyz") == "" \
                and re.sub(r"\d.*$", "", low) not in _TITLE_PLAIN:
            out.append(w.upper())
        elif re.fullmatch(r"[A-Za-z]{2,5}\d{2,4}[A-Za-z]?", w) and re.sub(r"\d.*$", "", low) in _TITLE_PLAIN:
            out.append(w.capitalize())
        elif w.isupper() and len(w) > 1:
            out.append(w)
        elif i > 0 and low in _TITLE_SMALL:
            out.append(low)
        elif w != low and w != w.capitalize():
            out.append(w)                                        # keep mixed-case such as iPhone / NLP-based
        elif re.search(r"\d", w) and re.search(r"[A-Za-z]", w):
            out.append(w.upper() if len(re.sub(r"\d", "", w)) <= 4 and re.sub(r"\d", "", w).lower() not in _TITLE_PLAIN
                       else w.capitalize())
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out).strip()


def extract_pdf_text(data: bytes) -> str:
    """Extract selectable text from a PDF. Raises ValueError with a friendly message."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ValueError("The 'pypdf' package is missing. Run: pip install pypdf") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception:
                raise ValueError("This PDF is password-protected. Please upload an unlocked copy.")
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read this PDF ({exc.__class__.__name__}). Try another file.") from exc
    text = "\n\n".join(pages)
    if not text.strip():
        raise ValueError("No selectable text found in this PDF (it may be a scanned image).")
    return text


def split_sentences(text: str) -> List[str]:
    """Regex sentence tokenizer that protects common abbreviations and decimals."""
    t = (text or "").strip()
    if not t:
        return []
    for ab in _ABBREVIATIONS:
        t = re.sub(re.escape(ab), lambda m: m.group(0).replace(".", "\u2024"), t, flags=re.I)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", t)
    out = []
    for p in parts:
        p = p.replace("\u2024", ".").strip()
        if len(p) >= 3:
            out.append(p)
    return out


# --------------------------------------------------------------------------- #
# Document parsing: headings, paragraphs, bullets -> sentences with structure
# --------------------------------------------------------------------------- #
@dataclass
class ParsedDoc:
    title: Optional[str]
    headings: List[str]
    sentences: List[str]
    sent_para: List[int]
    sent_heading: List[str]


@dataclass
class Chunk:
    text: str
    heading: str
    start: int
    end: int


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or _BULLET_ONLY_RE.match(s):
        return False
    if s.startswith("#"):
        return True
    core = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", s)
    if not core or len(core) > 80 or len(core.split()) > 10:
        return False
    if core.endswith(":") and len(core.split()) > 4:
        return False                       # "Knowledge representation has the following forms:" is a lead-in sentence
    return core[-1] not in ".!?;,"


def _split_inline_headings(block: str) -> List[str]:
    """PDF text often has headings glued to paragraphs ('Frames\nA frame is...'). Split them into own blocks."""
    lines = [ln for ln in block.split("\n") if ln.strip()]
    if len(lines) < 2:
        return [block]
    out: List[List[str]] = [[]]
    for k, ln in enumerate(lines):
        s_ = ln.strip()
        prev = lines[k - 1].strip() if k else ""
        nxt = lines[k + 1].strip() if k + 1 < len(lines) else ""
        is_inline_head = (
            _is_heading(s_) and len(s_.split()) <= 7 and (s_[:1].isupper() or s_[:1].isdigit())
            and not s_.startswith("#") and nxt[:1].isupper()
            and (not prev or prev[-1] in ".!?:" or _is_heading(prev))
            and not (s_.endswith(":") and not nxt)
        )
        if is_inline_head:
            if out[-1]:
                out.append([])
            out[-1].append(ln)
            out.append([])
        else:
            out[-1].append(ln)
    return ["\n".join(b) for b in out if b]


def _clean_heading(line: str) -> str:
    s = re.sub(r"^#+\s*", "", line.strip())
    s = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", s)
    return s.rstrip(":").strip()


def parse_document(text: str) -> ParsedDoc:
    blocks = [sb for b in re.split(r"\n\s*\n", text) if b.strip() for sb in _split_inline_headings(b)]
    title: Optional[str] = None
    headings: List[str] = []
    sentences: List[str] = []
    sent_para: List[int] = []
    sent_heading: List[str] = []
    current_heading = ""
    para_id = 0

    for bi, block in enumerate(blocks):
        lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        first = lines[0]
        if len(lines) == 1 and _is_heading(first):
            h = _clean_heading(first)
            if not h or h.lower() in FILLER_TITLES or re.fullmatch(r"[\d.\s]+", h):
                continue                                   # bare numbers / 'Idea' / 'Example' are not real headings
            if title is None and bi == 0:
                title = h
            else:
                headings.append(h)
                current_heading = h
            continue
        if len(lines) > 1 and first.endswith(":") and len(first.split()) <= 4 and _is_heading(first):
            hh = _clean_heading(first)
            if hh and hh.lower() not in FILLER_TITLES and not re.fullmatch(r"[\d.\s]+", hh):
                current_heading = hh
                headings.append(current_heading)
            lines = lines[1:]

        units: List[str] = []
        buf: List[str] = []
        for ln in lines:
            if _BULLET_RE.match(ln):
                if buf:
                    units.extend(split_sentences(" ".join(buf)))
                    buf = []
                item = _BULLET_RE.sub("", ln).strip()
                if item:
                    units.append(item if item[-1] in ".!?" else item + ".")
            else:
                buf.append(ln)
        if buf:
            units.extend(split_sentences(" ".join(buf)))
        units = [u for u in units if not is_toc_line(u) and not _SOCIAL_RE.search(u)]
        if not units:
            continue
        for u in units:
            sentences.append(u)
            sent_para.append(para_id)
            sent_heading.append(current_heading)
        para_id += 1

    # Fallback: text where every line looked like a heading (e.g. pasted bullet-less lines)
    if not sentences and text.strip():
        for ln in text.split("\n"):
            for u in split_sentences(ln):
                sentences.append(u)
                sent_para.append(para_id)
                sent_heading.append("")
        para_id += 1
    return ParsedDoc(title, headings, sentences, sent_para, sent_heading)


def build_chunks(doc: ParsedDoc, window: int = 3) -> List[Chunk]:
    """Group up to `window` consecutive sentences of the same paragraph into a retrievable chunk."""
    chunks: List[Chunk] = []
    n, i = len(doc.sentences), 0
    while i < n:
        j, p = i, doc.sent_para[i]
        while j < n and doc.sent_para[j] == p and j - i < window:
            j += 1
        chunks.append(Chunk(" ".join(doc.sentences[i:j]), doc.sent_heading[i], i, j))
        i = j
    return chunks


# --------------------------------------------------------------------------- #
# Concept-extraction helpers
# --------------------------------------------------------------------------- #
def _valid_concept_token(tok: str) -> bool:
    low = tok.lower()
    if low in STOPWORDS or low in JUNK_WORDS or _is_adverb(low):
        return False
    if len(low) >= 3:
        return True
    return len(tok) >= 2 and tok.isupper()


def _runs(sentence: str):
    """Yield runs of consecutive content words (no stop-words, no punctuation between)."""
    run, prev_end = [], 0
    for m in _WORD_RE.finditer(sentence):
        tok = m.group(0)
        if run and sentence[prev_end:m.start()].strip():
            yield run
            run = []
        if _valid_concept_token(tok):
            run.append((tok, m.start(), m.end()))
        elif run:
            yield run
            run = []
        prev_end = m.end()
    if run:
        yield run


def _token_stems(tok: str) -> List[str]:
    return [stem(p) for p in _TOKEN_RE.findall(tok.lower()) if p not in STOPWORDS]


def _is_sublist(small: tuple, big: tuple) -> bool:
    n = len(small)
    return any(big[i:i + n] == small for i in range(len(big) - n + 1))


def _display_term(surfaces: Counter) -> str:
    """Pick a nice display form: keep acronyms (ROC, AUC), otherwise Capitalise Each Word."""
    def inner_upper(s: str) -> bool:
        return any(w[1:] != w[1:].lower() for w in s.split())

    caps = [(c, s) for s, c in surfaces.items() if inner_upper(s)]
    if caps:
        return max(caps)[1]
    best = surfaces.most_common(1)[0][0]
    return " ".join(w[:1].upper() + w[1:].lower() if w.islower() or w[1:].islower() else w for w in best.split(" "))


def _html_mark(text: str, stems_to_mark: set) -> str:
    """HTML-escape `text` and wrap words whose stem is in `stems_to_mark` with <mark>."""
    safe = html.escape(text)

    def repl(m: re.Match) -> str:
        w = m.group(0)
        if w.lower() not in STOPWORDS and stem(w) in stems_to_mark:
            return f"<mark>{w}</mark>"
        return w

    return re.sub(r"(?<![&#\w])[A-Za-z][A-Za-z0-9]+", repl, safe)


def _html_mark_sets(text: str, classes: Dict[str, set]) -> str:
    """HTML-escape `text`; wrap words whose stem is in classes[name] as <mark class="name">."""
    safe = html.escape(text or "")

    def repl(m: re.Match) -> str:
        w = m.group(0)
        if w.lower() in STOPWORDS:
            return w
        st_ = stem(w)
        for cls, stems_ in classes.items():
            if st_ in stems_:
                return f'<mark class="{cls}">{w}</mark>'
        return w

    return re.sub(r"(?<![&#\w])[A-Za-z][A-Za-z0-9]+", repl, safe).replace("\n", "<br>")


def highlight_html(text: str, query: str) -> str:
    """Escape `text` and highlight every word that matches a word of `query` (stem-based)."""
    q = set(match_tokens(query or ""))
    return _html_mark_sets(text, {"hit": q}) if q else html.escape(text or "")


# --------------------------------------------------------------------------- #
# Small presentation helpers (used by the Streamlit UI)
# --------------------------------------------------------------------------- #
def compact_number(n) -> str:
    """12 -> '12', 1234 -> '1.2k', 50234 -> '50.2k', 999999 -> '1M' (never truncated with '...')."""
    try:
        v = float(n)
    except (TypeError, ValueError):
        return str(n)
    sign = "-" if v < 0 else ""
    v = abs(v)
    if v < 1000:
        return f"{sign}{int(round(v))}"
    units = ["k", "M", "B", "T"]
    idx = 0
    val = v / 1000.0
    while round(val, 1) >= 1000 and idx < len(units) - 1:
        val /= 1000.0
        idx += 1
    txt = f"{val:.1f}" if val < 100 else f"{val:.0f}"
    if txt.endswith(".0"):
        txt = txt[:-2]
    return f"{sign}{txt}{units[idx]}"


def speakable(text: str, max_chars: int = 6000) -> str:
    """Clean text so the browser's speech engine reads it naturally."""
    t = text or ""
    t = re.sub(r"<[^>]+>", " ", t)                       # strip any markup
    t = re.sub(r"_{3,}", " blank ", t)                   # masked terms in 'complete the principle'
    t = re.sub(r"[*`#>|~]+", " ", t)
    t = t.replace("&", " and ").replace("%", " percent").replace("->", " to ").replace("=>", " to ")
    t = re.sub(r"\s*[-\u2013\u2014]{1,2}\s+", ", ", t)   # spaced dashes become a pause
    t = re.sub(r"\s+", " ", t).strip()
    return t[:max_chars]


def confidence_label(pct: float):
    """(label, colour) for a 0-100 confidence value."""
    if pct >= 70:
        return "High", "#10B981"
    if pct >= 45:
        return "Medium", "#F59E0B"
    return "Low", "#EF4444"


def latest_attempts(history: list) -> list:
    """Keep only the most recent attempt of each question, ordered by question number."""
    latest = {}
    for rec in history or []:
        latest[rec.get("qid")] = rec
    return sorted(latest.values(), key=lambda r: r.get("qnum", 0))


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #
VERDICTS = [
    (8.0, "Excellent / Exam Ready", "#10B981"),
    (6.0, "Good / Needs Depth", "#F59E0B"),
    (0.0, "Weak / Review Required", "#EF4444"),
]


def verdict_for(score: float):
    for threshold, label, color in VERDICTS:
        if score >= threshold:
            return label, color
    return VERDICTS[-1][1], VERDICTS[-1][2]


class StudyEngine:
    """Builds every study artefact from raw notes. Instantiate once per document."""

    def __init__(self, text: str, title: str = ""):
        self.truncated = len(text or "") > MAX_CHARS
        self.text = strip_boilerplate(clean_text((text or "")[:MAX_CHARS]))
        self.doc = parse_document(self.text)
        self.sentences = self.doc.sentences
        self.chunks = build_chunks(self.doc)
        self.title = (title or self.doc.title or "Study Notes").strip()
        self.word_count = len(re.findall(r"\b\w+\b", self.text))
        self.problem = ""
        self._summary_cache: Dict[int, List[str]] = {}
        self._questions: Optional[List[dict]] = None
        self.sent_vec = None
        self.chunk_vec = None
        self._idf: Dict[str, float] = {}
        self._max_idf = 1.0
        self.concepts: List[dict] = []

        if not self.text:
            self.problem = "The document is empty."
        elif self.word_count < MIN_WORDS:
            self.problem = (f"Only {self.word_count} words found - please provide at least "
                            f"{MIN_WORDS} words of study material.")
        elif not self.sentences:
            self.problem = "No readable sentences were found in this document."
        self.ok = not self.problem
        if not self.ok:
            return

        self._build_vectorizers()
        if self.sent_vec is None:
            self.ok, self.problem = False, "The text has too little meaningful vocabulary to analyse."
            return
        self._sent_stems = [" ".join(match_tokens(s)) for s in self.sentences]
        self.concepts = self._extract_concepts(top_n=15)

    # ------------------------------------------------------------------ setup
    def _build_vectorizers(self) -> None:
        try:
            self.sent_vec = TfidfVectorizer(tokenizer=match_tokens, lowercase=False, token_pattern=None,
                                            sublinear_tf=True)
            self._sent_matrix = self.sent_vec.fit_transform(self.sentences)
            self._idf = dict(zip(self.sent_vec.get_feature_names_out(), self.sent_vec.idf_))
            self._max_idf = float(max(self.sent_vec.idf_))
        except ValueError:
            self.sent_vec = None
            return
        try:
            self.chunk_vec = TfidfVectorizer(tokenizer=match_tokens, lowercase=False, token_pattern=None,
                                             ngram_range=(1, 2), sublinear_tf=True)
            self._chunk_matrix = self.chunk_vec.fit_transform([c.text for c in self.chunks])
        except ValueError:
            self.chunk_vec = None

    # ------------------------------------------------------------------ stats
    @property
    def stats(self) -> dict:
        return {
            "words": self.word_count,
            "sentences": len(self.sentences),
            "read_minutes": max(1, math.ceil(self.word_count / 200)),
            "concepts": len(self.concepts),
        }

    def _context(self, i: int, after: int = 1, max_chars: int = 420, lead_heading: bool = False) -> str:
        """
        Sentence i plus up to `after` following sentences from the same paragraph.
        * A definition that ends with a colon ("Propositional logic:") is always completed with the next
          2-3 sentences so it is never cut off mid-thought.
        * With lead_heading=True a pronoun-led sentence ("It is a logic...") gets its section title prepended.
        """
        parts = [self.sentences[i]]
        para = self.doc.sent_para[i]
        end = i
        for j in range(i + 1, min(len(self.sentences), i + 1 + after)):
            if self.doc.sent_para[j] != para:
                break
            if len(" ".join(parts + [self.sentences[j]])) > max_chars:
                break
            parts.append(self.sentences[j])
            end = j
        if parts[-1].rstrip().endswith(":"):
            added = 0
            j = end + 1
            while j < len(self.sentences) and added < 3 and len(" ".join(parts)) < 900:
                parts.append(self.sentences[j])
                added += 1
                j += 1
        text = " ".join(parts)
        if lead_heading:
            head = self.doc.sent_heading[i]
            first = re.sub(r"[^a-z]", "", self.sentences[i].split()[0].lower()) if self.sentences[i].split() else ""
            if head and first in PRONOUN_START:
                text = f"{head}: {text}"
        return text

    def _pronoun_fixable(self, i: int) -> bool:
        """A pronoun-led sentence ('It is a logic ...') that sits under a heading becomes standalone when prefixed."""
        sent = self.sentences[i]
        words = sent.split()
        if not self.doc.sent_heading[i] or len(words) < 6 or has_broken_words(sent) or sent[-1:] not in ".!?":
            return False
        return re.sub(r"[^a-z]", "", words[0].lower()) in PRONOUN_START

    def _quality(self, s: str) -> float:
        """Down-weights fragments, broken OCR words, dangling pronoun openers and URLs for the summary."""
        q = 1.0
        words = s.split()
        if has_broken_words(s) or _SOCIAL_RE.search(s) or is_toc_line(s):
            q *= 0.05
        if words and re.sub(r"[^a-z]", "", words[0].lower()) in PRONOUN_START:
            q *= 0.5
        if s.rstrip().endswith(":"):
            q *= 0.3
        if s[:1].islower():
            q *= 0.5
        return q

    # ------------------------------------------------------------ 1. summary
    def _sentence_scores(self) -> np.ndarray:
        """Centrality of each sentence = cosine similarity to the TF-IDF centroid of the document."""
        centroid = np.asarray(self._sent_matrix.mean(axis=0))
        sims = cosine_similarity(self._sent_matrix, centroid).ravel()
        lengths = np.array([len(s.split()) for s in self.sentences])
        factor = np.where(lengths < 6, 0.3, np.where(lengths > 60, 0.6, 1.0))
        quality = np.array([self._quality(x) for x in self.sentences])
        return sims * factor * quality

    def summary(self, n: int = 5) -> List[str]:
        """Top-n most central sentences (TF-IDF scoring), returned in original reading order."""
        if n in self._summary_cache:
            return self._summary_cache[n]
        if len(self.sentences) <= n:
            result = list(self.sentences)
        else:
            scores = self._sentence_scores()
            sim = cosine_similarity(self._sent_matrix)
            chosen: List[int] = []
            while len(chosen) < n:                       # MMR: central but not repetitive
                best, best_val = -1, -1e9
                for i in range(len(scores)):
                    if i in chosen:
                        continue
                    redundancy = max((sim[i][j] for j in chosen), default=0.0)
                    val = 0.65 * scores[i] - 0.35 * redundancy
                    if val > best_val:
                        best, best_val = i, val
                chosen.append(best)
            result = [self.sentences[i] for i in sorted(chosen)]
        self._summary_cache[n] = result
        return result

    # ------------------------------------------------------------ 2. concepts
    def _extract_concepts(self, top_n: int = 10) -> List[dict]:
        sents, N = self.sentences, len(self.sentences)
        count: Counter = Counter()
        dfs: Dict[tuple, set] = defaultdict(set)
        surfaces: Dict[tuple, Counter] = defaultdict(Counter)
        defs: Dict[tuple, List[int]] = defaultdict(list)

        for si, s in enumerate(sents):
            seen_in_sentence = set()
            if has_broken_words(s):
                continue                                       # OCR-split text must not create concepts
            for run in _runs(s):
                run_stems = [_token_stems(t[0]) for t in run]
                for n in (1, 2, 3):
                    for i in range(len(run) - n + 1):
                        key = tuple(x for part in run_stems[i:i + n] for x in part)
                        if not key or len(key) > 4:
                            continue
                        start, end = run[i][1], run[i + n - 1][2]
                        token_id = (key, start)
                        if token_id in seen_in_sentence:
                            continue
                        seen_in_sentence.add(token_id)
                        count[key] += 1
                        dfs[key].add(si)
                        surfaces[key][s[start:end]] += 1
                        if start <= 60 and _DEF_AFTER.match(s[end:]):
                            defs[key].append(si)

        # Section titles are the most reliable topics in a handout: make them candidates even when the
        # exact phrase is never repeated in the body text (e.g. "Propositional Logic" followed by "It is ...").
        for h in dict.fromkeys(self.doc.headings):
            toks = [t for t in _TOKEN_RE.findall(h) if _valid_concept_token(t)]
            hkey = tuple(x for t in toks for x in _token_stems(t))
            if not 1 <= len(hkey) <= 4 or hkey in count or len(toks) != len(_TOKEN_RE.findall(h)):
                continue
            under = [i_ for i_, hh in enumerate(self.doc.sent_heading) if hh == h]
            if not under:
                continue
            count[hkey] = 1
            dfs[hkey].update(under[:3])
            surfaces[hkey][h] += 1

        heading_stems = [" ".join(match_tokens(h)) for h in self.doc.headings]
        cands: Dict[tuple, float] = {}
        for key, c in count.items():
            in_heading = any(f" {' '.join(key)} " in f" {h} " for h in heading_stems)
            nd = len(defs.get(key, []))
            if c < 2 and nd == 0 and not in_heading:
                continue
            idf = math.log((N + 1) / (len(dfs[key]) + 1)) + 1.0
            score = (1 + math.log(c)) * idf * {1: 1.0, 2: 1.5}.get(len(key), 1.6)
            generic = sum(t in GENERIC_STEMS for t in key) / len(key)
            score *= 0.2 if generic == 1 else (1 - 0.3 * generic)
            score += min(3, nd) * 4.0 + (3.5 if in_heading else 0.0)
            if any(w[1:] != w[1:].lower() for sf in surfaces[key] for w in sf.split()):
                score += 1.0                                   # acronym / mixed-case bonus
            cands[key] = score

        # Absorb unigrams/bigrams that almost always appear inside a longer candidate.
        keys = list(cands)
        for k in keys:
            # how often does k occur as part of exactly-one-word-longer candidates?
            inside = sum(count[k2] for k2 in keys if len(k2) == len(k) + 1 and _is_sublist(k, k2))
            longest = max((count[k2] for k2 in keys if len(k2) > len(k) and _is_sublist(k, k2)), default=0)
            if inside >= 0.5 * count[k] or longest >= 0.9 * count[k]:
                cands.pop(k, None)

        selected: List[dict] = []
        for key, score in sorted(cands.items(), key=lambda kv: -kv[1]):
            if len(selected) >= top_n:
                break
            kset = set(key)
            if any(kset <= set(sel["key"]) for sel in selected):
                continue
            if all(t in GENERIC_STEMS or t in JUNK_STEMS for t in key):
                continue
            if any(len(t) < 2 for t in key) or any(t.isdigit() for t in key):
                continue
            order: List[int] = sorted(defs.get(key, [])) + sorted(dfs[key])
            head_first = [i_ for i_ in sorted(dfs[key]) if self.doc.sent_heading[i_]
                          and f" {' '.join(key)} " in f" {' '.join(match_tokens(self.doc.sent_heading[i_]))} "]
            order = order[:len(defs.get(key, []))] + head_first[:1] + order[len(defs.get(key, [])):]
            good = [i_ for i_ in order if is_well_formed(sents[i_])
                    or (head_first and i_ == head_first[0] and self._pronoun_fixable(i_))]
            idx = good[0] if good else (min(defs[key]) if defs.get(key) else min(dfs[key]))
            in_def = Counter({sf: c_ for sf, c_ in surfaces[key].items() if sf in sents[idx]})
            selected.append({
                "key": key,
                "term": _display_term(in_def or surfaces[key]),
                "surfaces": [s for s, _ in surfaces[key].most_common()],
                "count": count[key],
                "score": round(score, 2),
                "sent_idx": idx,
                "definition": self._context(idx, after=1, max_chars=420, lead_heading=True),
                "reference": self._context(idx, after=2, max_chars=650, lead_heading=True),
                "wellformed": bool(good) or self._pronoun_fixable(idx),
                "heading": self.doc.sent_heading[idx],
            })
        return selected

    # ------------------------------------------------------------ 3. questions
    def _concept_sentences(self, concept: dict) -> set:
        needle = f" {' '.join(concept['key'])} "
        return {i for i, s in enumerate(self._sent_stems) if needle in f" {s} "}

    @property
    def questions(self) -> List[dict]:
        if self._questions is None:
            self._questions = self._build_questions() if self.ok else []
        return self._questions

    def _build_questions(self, max_questions: int = 15) -> List[dict]:
        """
        Complete, standalone conceptual / analytical questions.
        Only concepts with a well-formed definition are used, and no fill-in-the-blank or pronoun-led
        prompts are generated - every question names its topic explicitly.
        """
        pool = [c for c in self.concepts if c.get("wellformed")]
        concepts = (pool if len(pool) >= 4 else self.concepts)[:10]
        explain, relate, analyze = [], [], []

        # (a) "Explain the concept and significance of X"
        for c in concepts[:8]:
            explain.append({
                "qtype": "Concept", "topic": c["term"], "heading": c.get("heading", ""),
                "question": f"Explain the concept and significance of {c['term']} based on your notes.",
                "reference": c["reference"],
            })

        # (b) "How does A relate to B?" - pairs that co-occur in the notes
        top = concepts[:8]
        sent_sets = [self._concept_sentences(c) for c in top]
        pairs = []
        for a_ in range(len(top)):
            for b_ in range(a_ + 1, len(top)):
                both = sent_sets[a_] & sent_sets[b_]
                near = {i for i in sent_sets[a_] if i + 1 in sent_sets[b_] and
                        self.doc.sent_para[i] == self.doc.sent_para[i + 1]}
                strength = len(both) + 0.5 * len(near)
                if strength > 0:
                    pairs.append((strength, a_, b_, sorted(both) or sorted(near)))
        pairs.sort(key=lambda p_: -p_[0])
        used_pairs = set()
        for _, a_, b_, idxs in pairs:
            if len(relate) >= 3:
                break
            if (a_, b_) in used_pairs:
                continue
            used_pairs.add((a_, b_))
            relate.append({
                "qtype": "Relationship", "topic": f"{top[a_]['term']} & {top[b_]['term']}",
                "heading": self.doc.sent_heading[idxs[0]],
                "question": f"How does {top[a_]['term']} relate to {top[b_]['term']}? Use ideas from your notes.",
                "reference": self._context(idxs[0], after=1, max_chars=650, lead_heading=True),
            })
        if len(relate) < 2:                                    # fallback: contrast two top concepts
            for a_, b_ in [(0, 1), (1, 2)]:
                if b_ < len(top) and len(relate) < 2:
                    relate.append({
                        "qtype": "Relationship", "topic": f"{top[a_]['term']} & {top[b_]['term']}",
                        "heading": top[a_].get("heading", ""),
                        "question": f"How does {top[a_]['term']} relate to {top[b_]['term']}? Use ideas from your notes.",
                        "reference": f"{top[a_]['definition']} {top[b_]['definition']}",
                    })

        # (c) analytical questions (why / how / characteristics) - replaces fill-in-the-blank prompts
        templates = [
            "Why {be} {t} important? Support your answer with details from your notes.",
            "Describe the key characteristics of {t} and explain where {they} {be} applied.",
            "What problem {do} {t} address, and how {do} {they} work?",
            "Explain {t} in your own words and give an example or application from your notes.",
        ]
        for n_, c in enumerate(list(reversed(concepts))[:4]):
            plural = _is_plural_term(c["term"])
            analyze.append({
                "qtype": "Analytical", "topic": c["term"], "heading": c.get("heading", ""),
                "question": templates[n_ % len(templates)].format(
                    t=c["term"], be="are" if plural else "is", they="they" if plural else "it",
                    do="do" if plural else "does"),
                "reference": c["reference"],
            })

        # Interleave the three families so the session feels varied.
        ordered: List[dict] = []
        for k in range(max(len(explain), len(relate), len(analyze))):
            for fam in (explain, relate, analyze):
                if k < len(fam):
                    ordered.append(fam[k])
        # Last-resort fallback for very flat notes: ask about the most central, well-formed sentences.
        if not ordered:
            scores = self._sentence_scores()
            for i in np.argsort(-scores):
                if len(ordered) >= 5:
                    break
                s_ = self.sentences[int(i)]
                if not is_well_formed(s_):
                    continue
                head = self.doc.sent_heading[int(i)] or "this section of your notes"
                ordered.append({"qtype": "Concept", "topic": head if self.doc.sent_heading[int(i)] else "Key idea",
                                "heading": self.doc.sent_heading[int(i)],
                                "question": f"Summarise the key ideas of {head} in your own words.",
                                "reference": self._context(int(i), after=2, lead_heading=True)})
        ordered = ordered[:max_questions]
        for n, q in enumerate(ordered, 1):
            q["id"] = f"q{n}"
            q.setdefault("heading", "")
        return ordered

    def hint(self, question: dict, n_terms: int = 3) -> dict:
        """A gentle clue: a few supporting terms (never the topic itself) and where to look in the notes."""
        topic_stems = set(match_tokens(question.get("topic", "")))
        terms = [t["surface"] for t in self.key_terms(question["reference"])
                 if t["stem"] not in topic_stems][:n_terms]
        total = len(self.key_terms(question["reference"]))
        head = question.get("heading", "")
        clue = f"A strong answer touches about {max(2, total // 2)} key ideas"
        clue += f" and comes from the section \u201c{head}\u201d." if head else "."
        return {"terms": terms, "section": head, "clue": clue}

    def clean_terms(self, terms) -> List[str]:
        return clean_terms(terms)

    # ------------------------------------------------------------ 4. grading
    def key_terms(self, reference: str, k: Optional[int] = None) -> List[dict]:
        """Most important words of the reference answer (TF-IDF weighted)."""
        counts: Counter = Counter()
        surf: Dict[str, str] = {}
        for m in _TOKEN_RE.finditer(reference):
            tok = m.group(0)
            low = tok.lower()
            if low in STOPWORDS or low in JUNK_WORDS or _is_adverb(low):
                continue
            if len(low) < 3 and not (tok.isupper() or any(ch.isdigit() for ch in tok)):
                continue
            st = stem(low)
            counts[st] += 1
            surf.setdefault(st, tok if tok.isupper() else low)
        if not counts:
            return []
        if k is None:
            k = min(8, max(3, round(0.4 * len(counts))))

        def weight(st: str) -> float:
            w = (1 + math.log(counts[st])) * self._idf.get(st, self._max_idf)
            return w * (0.3 if st in GENERIC_STEMS else 1.0)

        ranked = sorted(counts, key=lambda s_: -weight(s_))[:k]
        return [{"stem": st, "surface": surf[st]} for st in ranked]

    def grade(self, answer: str, question: dict) -> dict:
        """
        Score out of 10 =  10 * (0.40 * scaled TF-IDF cosine  +  0.60 * key-term coverage)
        (cosine is rescaled because students paraphrase: 0.55 similarity already counts as full marks)
        Very short answers are penalised so one-word replies cannot score well.

        The result also explains *why* the score was given: a points breakdown, the student's
        answer with covered terms highlighted, the model answer with covered / missed terms
        highlighted, and a grading-confidence value (how much the two signals agree and whether
        the answer was long enough to be judged reliably).
        """
        reference = question["reference"]
        answer = (answer or "").strip()
        words = len(answer.split())
        terms = self.key_terms(reference)
        ans_stems = set(match_tokens(answer))

        matched = [t for t in terms if t["stem"] in ans_stems]
        missing = [t for t in terms if t["stem"] not in ans_stems]
        coverage = len(matched) / len(terms) if terms else 0.0

        cos = 0.0
        if answer and self.sent_vec is not None:
            mat = self.sent_vec.transform([reference, answer])
            if mat[0].nnz and mat[1].nnz:
                cos = float(cosine_similarity(mat[0], mat[1])[0, 0])
        scaled = min(1.0, cos / 0.55)

        sim_points = 4.0 * scaled
        cov_points = 6.0 * coverage
        penalty = 1.0
        if words == 0:
            penalty = 0.0
        elif words < 3:
            penalty = 0.5
        elif words < 8:
            penalty = 0.8
        raw = (sim_points + cov_points) * penalty
        score = round(max(0.0, min(10.0, raw)), 1)
        label, color = verdict_for(score)

        # ---- grading confidence: do both signals agree, and is there enough text to judge? ----
        agree = 1.0 - abs(scaled - coverage)
        length_factor = min(1.0, words / 25.0) if words else 0.0
        confidence_pct = int(round(100 * (0.55 * agree + 0.45 * length_factor)))
        if words == 0:
            confidence_pct = 0
        conf_label, conf_color = confidence_label(confidence_pct)

        # ---- evidence: why was this score given? ----
        why = []
        if terms:
            why.append(f"Key-term coverage: you used {len(matched)} of {len(terms)} important terms from the "
                       f"reference answer ({round(coverage * 100)}%) = {cov_points:.1f} of 6.0 points.")
        why.append(f"Meaning match: your answer is {round(cos * 100)}% similar to the reference "
                   f"(about 55% counts as full marks) = {sim_points:.1f} of 4.0 points.")
        if penalty < 1.0 and words:
            why.append(f"Length adjustment: only {words} word{'s' if words != 1 else ''} written, so the total "
                       f"was reduced by {round((1 - penalty) * 100)}%. Add detail for a fairer score.")
        if words and words < 25:
            why.append("Confidence is limited because the answer is short - a fuller answer is judged more reliably.")
        elif words and agree < 0.6:
            why.append("Confidence is limited because wording similarity and key-term coverage disagree "
                       "(you may have paraphrased heavily or reused phrases without the key terms).")

        hit_stems = {t["stem"] for t in matched}
        miss_stems = {t["stem"] for t in missing}
        return {
            "score": score, "verdict": label, "color": color,
            "similarity_pct": round(cos * 100), "coverage_pct": round(coverage * 100),
            "matched": [t["surface"] for t in matched], "missing": [t["surface"] for t in missing],
            "word_count": words,
            "confidence_pct": confidence_pct, "confidence_label": conf_label, "confidence_color": conf_color,
            "similarity_points": round(sim_points, 1), "coverage_points": round(cov_points, 1),
            "penalty": penalty, "why": why,
            "answer_html": _html_mark_sets(answer, {"hit": hit_stems}) if answer else "",
            "reference_html": _html_mark_sets(reference, {"hit": hit_stems, "miss": miss_stems}),
        }

    # ------------------------------------------------------------ 5. document Q&A
    def suggested_questions(self, n: int = 4) -> List[str]:
        """Grammatical quick-topic chips: 'Explain: Semantic Networks'."""
        pool = [c for c in self.concepts if c.get("wellformed")] or self.concepts
        return [f"Explain: {c['term']}" for c in pool[:n]]

    @staticmethod
    def clean_query(query: str) -> str:
        """'Explain: Semantic Networks' / 'What is recall?' -> the content words only."""
        q = (query or "").strip()
        q = re.sub(r"^\s*(?:explain|define|describe|what\s+(?:is|are)|tell\s+me\s+about)\b\s*:?\s*", "", q, flags=re.I)
        return q.strip(" ?.!") or (query or "").strip()

    def _window(self, i: int, min_s: int = 2, max_s: int = 3, max_chars: int = 640):
        """A cohesive 2-3 sentence context window starting at the best-matching sentence."""
        n, para = len(self.sentences), self.doc.sent_para[i]
        lo = hi = i
        while hi - lo + 1 < max_s and hi + 1 < n and self.doc.sent_para[hi + 1] == para \
                and len(" ".join(self.sentences[lo:hi + 2])) <= max_chars:
            hi += 1
        while hi - lo + 1 < min_s and lo - 1 >= 0 and self.doc.sent_para[lo - 1] == para:
            lo -= 1
        while hi - lo + 1 < min_s and hi + 1 < n:
            hi += 1
        text = " ".join(self.sentences[lo:hi + 1])
        extra = 0
        while text.rstrip().endswith(":") and hi + 1 < n and extra < 3:
            hi += 1
            extra += 1
            text = " ".join(self.sentences[lo:hi + 1])
        return text, lo, hi

    def sections(self) -> List[str]:
        """Distinct section headings that own at least one retrievable passage (for the Q&A filter)."""
        seen: List[str] = []
        for ch in self.chunks:
            if ch.heading and ch.heading not in seen:
                seen.append(ch.heading)
        return seen

    def search(self, query: str, top_k: int = 3, min_score: float = 0.05,
               section: Optional[str] = None) -> List[dict]:
        """
        Retrieve the most relevant passages; nothing is generated, so nothing can be hallucinated.

        Every result carries the evidence for *why* it matched: the calibrated relevance %, the share
        of query terms found in the passage, a confidence label, the single best-matching sentence
        (the "key sentence"), the matched / missing query terms and the sentence numbers in the notes.
        """
        query = self.clean_query(query)
        if not (query or "").strip() or self.chunk_vec is None:
            return []
        qv = self.chunk_vec.transform([query])
        if qv.nnz == 0:
            return []
        sims = cosine_similarity(qv, self._chunk_matrix).ravel()
        if section:
            mask = np.array([1.0 if c.heading == section else 0.0 for c in self.chunks])
            sims = sims * mask
        q_stems = set(match_tokens(query))
        q_surface: Dict[str, str] = {}
        for w in _TOKEN_RE.findall(query):
            if w.lower() not in STOPWORDS:
                q_surface.setdefault(stem(w), w.lower())

        sent_q = self.sent_vec.transform([query]) if self.sent_vec is not None else None
        results = []
        for idx in np.argsort(-sims)[:top_k]:
            s = float(sims[idx])
            if s < min_score:
                continue
            chunk = self.chunks[int(idx)]
            c_stems = set(match_tokens(chunk.text))
            hit_words = sorted({w for w in _TOKEN_RE.findall(chunk.text) if stem(w) in q_stems})
            found = q_stems & c_stems
            coverage = len(found) / len(q_stems) if q_stems else 0.0
            relevance = int(round(100 * (1 - math.exp(-4 * s))))

            # key sentence = the sentence inside the passage closest to the question
            best_i = chunk.start
            if sent_q is not None and sent_q.nnz:
                s_sims = cosine_similarity(sent_q, self._sent_matrix[chunk.start:chunk.end]).ravel()
                if s_sims.size:
                    best_i = chunk.start + int(np.argmax(s_sims))
            parts = []
            for si in range(chunk.start, chunk.end):
                piece = _html_mark(self.sentences[si], q_stems)
                parts.append(f'<span class="cl-keysent">{piece}</span>' if si == best_i else piece)
            answer_text, win_lo, win_hi = self._window(best_i)

            confidence_pct = int(round(0.6 * relevance + 0.4 * 100 * coverage))
            conf_label, conf_color = confidence_label(confidence_pct)
            results.append({
                "text": chunk.text,
                "html": " ".join(parts),
                "heading": chunk.heading,
                "cosine": s,
                # saturating calibration so typical TF-IDF cosines (0.1-0.5) map to a readable 0-100%
                "relevance_pct": relevance,
                "matched_terms": sorted({w.lower() for w in hit_words}),
                "missing_terms": sorted(q_surface[st_] for st_ in q_stems - c_stems if st_ in q_surface),
                "overlap": len(found),
                "query_coverage_pct": int(round(100 * coverage)),
                "confidence_pct": confidence_pct,
                "confidence_label": conf_label,
                "confidence_color": conf_color,
                "key_sentence": self.sentences[best_i],
                "answer_text": answer_text,
                "sentence_range": (chunk.start + 1, chunk.end),     # 1-based, inclusive
                "answer_range": (win_lo + 1, win_hi + 1),
                "answer_html": _html_mark(answer_text, q_stems),
            })
        return results

    def answer(self, query: str, top_k: int = 3, section: Optional[str] = None) -> dict:
        """Direct extractive answer (best sentence of the best passage) + supporting passages."""
        results = self.search(query, top_k=top_k, section=section)
        q_key = tuple(x for w in _TOKEN_RE.findall(self.clean_query(query).lower()) if w not in STOPWORDS
                      for x in [stem(w)])
        concept = next((c for c in self.concepts if c["key"] == q_key), None)
        if results and concept is not None:
            results[0] = dict(results[0], answer_text=concept["reference"],
                              answer_html=_html_mark(concept["reference"], set(q_key)),
                              answer_range=(concept["sent_idx"] + 1, concept["sent_idx"] + 1))
        if not results:
            return {"query": query, "answer": "", "confidence_pct": 0, "confidence_label": "Low",
                    "confidence_color": "#EF4444", "results": []}
        top = results[0]
        return {"query": query, "answer": top["answer_text"], "confidence_pct": top["confidence_pct"],
                "confidence_label": top["confidence_label"], "confidence_color": top["confidence_color"],
                "heading": top["heading"], "results": results}

    # ------------------------------------------------------------ 6. concept search / filter
    def topic_chips(self, n: int = 12) -> List[str]:
        """Quick-topic chip labels (the strongest concepts)."""
        return [c["term"] for c in self.concepts[:n]]

    def filter_concepts(self, query: str = "", topic: Optional[str] = None) -> List[dict]:
        """
        Filter extracted concepts by free-text keyword and/or a clicked topic chip.

        * keyword  : matches the term itself or any word of its explanation (stem-based, AND semantics)
        * topic    : the chip's own concept first, then concepts whose explanation mentions that topic
        Each returned dict is a copy of the concept with `rank` (position in the full list) and
        `match` ("exact" | "related" | "keyword" | "all").
        """
        out: List[dict] = []
        q_stems = set(match_tokens(query or ""))
        q_raw = (query or "").strip().lower()
        topic_key = None
        if topic:
            topic_key = next((c["key"] for c in self.concepts if c["term"] == topic), None)

        for rank, c in enumerate(self.concepts, 1):
            item = dict(c, rank=rank, match="all")
            blob_stems = set(match_tokens(c["term"] + " " + c["definition"]))
            term_l = c["term"].lower()

            if topic_key is not None:
                if c["key"] == topic_key:
                    item["match"] = "exact"
                elif set(topic_key) <= blob_stems:
                    item["match"] = "related"
                else:
                    continue
            if q_raw:
                term_hit = q_raw in term_l or (q_stems and q_stems <= set(c["key"]))
                if not (term_hit or (q_stems and q_stems <= blob_stems)):
                    continue
                if item["match"] == "all":
                    item["match"] = "keyword"
                item["term_hit"] = bool(term_hit)
            out.append(item)

        order = {"exact": 0, "keyword": 1, "related": 2, "all": 3}
        if topic_key is not None or q_raw:
            out.sort(key=lambda d: (order.get(d["match"], 3), 0 if d.get("term_hit") else 1, d["rank"]))
        return out

    # ------------------------------------------------------------ 7. export
    def study_sheet_markdown(self) -> str:
        lines = [f"# {self.title} - Study Sheet", "", "## Executive Summary", ""]
        lines += [f"- {s}" for s in self.summary(5)]
        lines += ["", "## Key Concepts", ""]
        for c in self.concepts:
            lines += [f"### {c['term']}", c["definition"], ""]
        lines += ["---", "Generated locally by ConceptLens AI (zero-API study lab)."]
        return "\n".join(lines)

    def session_snapshot(self, history: list) -> dict:
        """Numbers shown at the top of the exported report."""
        latest = latest_attempts(history)
        avg = (sum(r["score"] for r in latest) / len(latest)) if latest else None
        return {
            "title": self.title, "words": self.word_count, "sentences": len(self.sentences),
            "concepts": len(self.concepts), "questions_total": len(self.questions),
            "attempted": len(latest), "attempts": len(history or []),
            "average": avg, "readiness": (avg * 10) if avg is not None else None,
        }

    def build_session_report(self, history: list, fmt: str = "md") -> str:
        """Clean, self-contained study-session report. fmt = 'md' (Markdown) or 'html' (printable page)."""
        return build_session_report(self, history, fmt)


# --------------------------------------------------------------------------- #
# Study-session report (concepts + viva practice results)
# --------------------------------------------------------------------------- #
def _fmt_list(items) -> str:
    return ", ".join(items) if items else "-"


def build_session_report(engine: "StudyEngine", history: list, fmt: str = "md") -> str:
    from datetime import datetime

    snap = engine.session_snapshot(history)
    latest = latest_attempts(history)
    weak = [r for r in latest if r["score"] < 6.0]
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    avg_txt = f"{snap['average']:.1f} / 10" if snap["average"] is not None else "-"
    ready_txt = f"{snap['readiness']:.0f}%" if snap["readiness"] is not None else "-"
    summary = engine.summary(5)

    if fmt == "html":
        e = html.escape
        css = ("body{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:860px;margin:32px auto;padding:0 20px;"
               "color:#241B3D;line-height:1.6}h1{background:linear-gradient(90deg,#7C3AED,#EC4899,#F97316);"
               "-webkit-background-clip:text;background-clip:text;color:transparent;margin-bottom:0}"
               "h2{border-bottom:3px solid #EDE9FE;padding-bottom:6px;margin-top:34px}h3{margin-bottom:4px;color:#5B21B6}"
               ".meta{color:#6B5F86;font-size:.9rem}.grid{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}"
               ".stat{flex:1 1 130px;border:1px solid #E9D5FF;border-radius:14px;padding:12px 14px;background:#FAF5FF}"
               ".stat b{display:block;font-size:1.5rem;color:#7C3AED}.card{border:1px solid #E9D5FF;border-radius:14px;"
               "padding:14px 18px;margin:14px 0;page-break-inside:avoid}.badge{display:inline-block;color:#fff;"
               "border-radius:999px;padding:2px 12px;font-weight:700;font-size:.8rem}.quote{border-left:4px solid #F59E0B;"
               "background:#FFFBEB;padding:8px 14px;border-radius:6px}.ans{border-left:4px solid #7C3AED;background:#F5F3FF;"
               "padding:8px 14px;border-radius:6px}.hit{color:#047857;font-weight:600}.miss{color:#BE123C;font-weight:600}"
               "@media print{body{margin:0}.card{box-shadow:none}}")
        out = [f"<!doctype html><html><head><meta charset='utf-8'><title>{e(engine.title)} - Study Session Report</title>"
               f"<style>{css}</style></head><body>",
               f"<h1>{e(engine.title)}</h1><div class='meta'>Study Session Report &middot; {stamp} &middot; "
               f"generated by ConceptLens AI</div>",
               "<div class='grid'>"
               f"<div class='stat'><b>{snap['concepts']}</b>concepts</div>"
               f"<div class='stat'><b>{snap['attempted']} / {snap['questions_total']}</b>questions attempted</div>"
               f"<div class='stat'><b>{e(avg_txt)}</b>average score</div>"
               f"<div class='stat'><b>{e(ready_txt)}</b>readiness</div></div>",
               "<h2>Executive Summary</h2><ul>" + "".join(f"<li>{e(x)}</li>" for x in summary) + "</ul>",
               "<h2>Key Concepts</h2>"]
        for c in engine.concepts:
            out.append(f"<div class='card'><h3>{e(c['term'])}</h3><div>{e(c['definition'])}</div></div>")
        out.append("<h2>Viva Practice Results</h2>")
        if not latest:
            out.append("<p><i>No viva answers were submitted in this session.</i></p>")
        for r in latest:
            col = verdict_for(r["score"])[1]
            out.append(
                f"<div class='card'><h3>Q{r['qnum']} &middot; {e(str(r.get('qtype', '')))} &middot; {e(str(r['topic']))}</h3>"
                f"<span class='badge' style='background:{col}'>{r['score']:.1f} / 10 &middot; "
                f"{e(r.get('verdict') or verdict_for(r['score'])[0])}</span>"
                f"<p><b>Question:</b> {e(r['question'])}</p>")
            if r.get("answer"):
                out.append(f"<div class='ans'><b>Your answer:</b> {e(r['answer'])}</div>")
            meta = []
            if r.get("similarity_pct") is not None:
                meta.append(f"Semantic similarity {r['similarity_pct']}%")
            if r.get("coverage_pct") is not None:
                meta.append(f"Key-term coverage {r['coverage_pct']}%")
            if r.get("confidence_pct") is not None:
                meta.append(f"Grading confidence {r['confidence_pct']}%")
            if meta:
                out.append(f"<p class='meta'>{' &middot; '.join(meta)}</p>")
            out.append(f"<p><b>Covered:</b> <span class='hit'>{e(_fmt_list(r.get('matched')))}</span><br>"
                       f"<b>Missing:</b> <span class='miss'>{e(_fmt_list(clean_terms(r.get('missing'))))}</span></p>"
                       f"<div class='quote'><b>Model answer (from your notes):</b> {e(r['reference'])}</div></div>")
        if latest:
            out.append("<h2>Weak Topics Action Plan</h2>")
            if not weak:
                out.append("<p>No weak topics - every answered question scored 6.0 or higher.</p>")
            for r in weak:
                out.append(f"<div class='card'><h3>Q{r['qnum']} &middot; {e(str(r['topic']))} ({r['score']:.1f}/10)</h3>"
                           f"<p><b>Revise:</b> <span class='miss'>{e(_fmt_list(clean_terms(r.get('missing'))))}</span></p>"
                           f"<div class='quote'>{e(r['reference'])}</div></div>")
        out.append("<p class='meta'>Tip: use your browser's Print &rarr; Save as PDF to keep a copy.</p></body></html>")
        return "".join(out)

    # ---------------- Markdown ----------------
    L = [f"# {engine.title} - Study Session Report", "",
         f"_Generated {stamp} by ConceptLens AI_", "",
         "## Snapshot", "",
         f"- Words analysed: {snap['words']:,} ({snap['sentences']:,} sentences)",
         f"- Key concepts extracted: {snap['concepts']}",
         f"- Viva questions attempted: {snap['attempted']} / {snap['questions_total']} "
         f"({snap['attempts']} total attempts)",
         f"- Average viva score: {avg_txt}", f"- Readiness: {ready_txt}", "",
         "## Executive Summary", ""]
    L += [f"- {x}" for x in summary]
    L += ["", "## Key Concepts", ""]
    for c in engine.concepts:
        L += [f"### {c['term']}", c["definition"], ""]
    L += ["## Viva Practice Results", ""]
    if not latest:
        L += ["_No viva answers were submitted in this session._", ""]
    for r in latest:
        L += [f"### Q{r['qnum']} - {r.get('qtype', '')} - {r['topic']}: {r['score']:.1f}/10 "
              f"({r.get('verdict') or verdict_for(r['score'])[0]})", "",
              f"**Question:** {r['question']}", ""]
        if r.get("answer"):
            L += [f"**Your answer:** {r['answer']}", ""]
        meta = []
        if r.get("similarity_pct") is not None:
            meta.append(f"semantic similarity {r['similarity_pct']}%")
        if r.get("coverage_pct") is not None:
            meta.append(f"key-term coverage {r['coverage_pct']}%")
        if r.get("confidence_pct") is not None:
            meta.append(f"grading confidence {r['confidence_pct']}%")
        if meta:
            L += ["- " + "; ".join(meta)]
        L += [f"- Covered: {_fmt_list(r.get('matched'))}", f"- Missing: {_fmt_list(clean_terms(r.get('missing')))}", "",
              f"> **Model answer (from your notes):** {r['reference']}", ""]
    if latest:                                   # hidden until at least one viva question was attempted
        L += ["## Weak Topics Action Plan", ""]
        if not weak:
            L += ["No weak topics - every answered question scored 6.0 or higher.", ""]
        for r in weak:
            L += [f"### Q{r['qnum']} - {r['topic']} ({r['score']:.1f}/10)",
                  f"Revise: {_fmt_list(clean_terms(r.get('missing')))}", "", f"> {r['reference']}", ""]
    L += ["---", "Generated by ConceptLens AI."]
    return "\n".join(L)
