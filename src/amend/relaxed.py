"""Relaxed AMEND / ZER: re-count a judge's saved correction, forgiving changes where the draft already matches what was
said or meant.

Strict AMEND counts every character the judge changed. Relaxed AMEND keeps the same judge output and the same denominator,
but a changed span is free when the draft's words are the same as the SPOKEN text or the INTENDED text, or differ only in
spacing/case/accents, or are a sound-alike person name / email username, or an equivalent file extension. No new LLM call
is made. Full rules, rationale and examples: docs/RELAXED.md.

    from amend.relaxed import relaxed_char_edits
    relaxed, chars, strict = relaxed_char_edits(draft, fixed, spoken, intended, ents=[("Rohit", "person_name")])

Entity types used: "person_name" and "email_or_url_or_handle"; other types (brand, place, code term ...) are kept exact.
Needs the optional extra: pip install "amend-va[relaxed]" (whisper-normalizer, gender-guesser).
"""
import difflib, functools, re, unicodedata
from .metric import char_edits, normalize


@functools.lru_cache(maxsize=None)
def _wn_engine():
    try:
        from whisper_normalizer.english import EnglishTextNormalizer
    except ImportError as e:  # pragma: no cover
        raise ImportError("relaxed scoring needs the optional extra: pip install 'amend-va[relaxed]'") from e
    return EnglishTextNormalizer()


def _WN(t):
    return _wn_engine()(t)


SAME_WORD = [(" all right ", " alright ")]                          # accepted spellings of one word
@functools.lru_cache(maxsize=None)
def wn(t):
    t = " " + " ".join(_WN(t).split()) + " "
    for a, b in SAME_WORD: t = t.replace(a, b)
    return t
deacc = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

# ---- sound key (consonant skeleton; spelling-only differences folded, no voiced/unvoiced swaps)
_SK = [(re.compile(p), r) for p, r in [
    (r"ph", "f"), (r"ck", "k"), (r"q", "k"), (r"x", "ks"), (r"^kn", "n"), (r"^wr", "r"), (r"tch", "ch"), (r"cch", "ch"), (r"ch", "C"),
    (r"c(?=[eiy])", "s"), (r"c", "k"), (r"z", "s"), (r"(?<=[bdgjkpt])h", ""), (r"ee|ea|ie|ei|ey|y", "i"), (r"aa", "a"), (r"oo", "u"),
    (r"(?<=[aeiou])h$", ""), (r"(?<=.{3}[^aeiou])e$", ""), (r"(.)\1+", r"\1")]]
def sound_key(w):
    w = "".join(c for c in deacc(w.lower()) if c.isalnum()).replace("th", "T")
    for p, r in _SK: w = p.sub(r, w)
    return w
def skeleton(w): return re.sub(r"[aeiouy]+", "", re.sub(r"(?<=[aeiou])w", "", sound_key(w)))
has_vowel = lambda w: bool(re.search(r"[aeiouy]", w))

# ---- entities
NAME_T, EMAIL_T = "person_name", "email_or_url_or_handle"
def email_key(toks):
    s = " " + " ".join(toks) + " "
    for a, b in ((" dot ", "."), (" at ", "@"), (" underscore ", "_"), (" dash ", "-"), (" hyphen ", "-"), (" slash ", "/")): s = s.replace(a, b)
    return re.sub(r"\s+", "", deacc(s.lower()))
SPOKEN_SYM = {"dot", "at", "underscore", "dash", "hyphen", "slash"}
def email_parts(k):
    ps = [p for p in re.split(r"([@._/\-]|\d+)", k) if p]
    tld = max((i for i, p in enumerate(ps) if p == "."), default=-1) + 1
    return ps, tld
def email_alike(draft_toks, ent):
    """Email: only the letter parts of the USERNAME may be respelled; symbols, digits and the whole domain stay exact.
    Handle (@name): its letter parts may be respelled. A plain URL/domain (example.com, docs.example.org) is never relaxed."""
    ek = email_key(normalize(ent).split())
    if "@" not in ek: return False
    if SPOKEN_SYM & set(draft_toks): return False                 # written as words ("jane dot doe at ...") = wrong format, always counted
    dk = re.sub(r"\s+", "", deacc(" ".join(draft_toks).lower()))
    if ek.startswith("@"): du, eu, dd, ed = dk.lstrip("@"), ek.lstrip("@"), "", ""
    else:
        if dk.count("@") != 1: return False
        (du, dd), (eu, ed) = dk.split("@"), ek.split("@")
    if dd != ed: return False
    pa, pb = email_parts(du)[0], email_parts(eu)[0]
    if len(pa) != len(pb) or not pa: return False
    for x, y in zip(pa, pb):
        if re.fullmatch(r"[@._/\-]|\d+", y) or not has_vowel(y):
            if x != y: return False
        elif not has_vowel(x) or skeleton(x) != skeleton(y): return False
    return True
def name_alike(draft_toks, fix_toks):
    if not draft_toks or not all(has_vowel(w) for w in draft_toks): return False
    return "".join(skeleton(w) for w in draft_toks) == "".join(skeleton(w) for w in fix_toks) != ""
def sub_of(fix_toks, ent_toks):
    n = len(fix_toks)
    return n > 0 and any(ent_toks[i:i + n] == fix_toks for i in range(len(ent_toks) - n + 1))
def _poss(toks):
    """drop a trailing possessive 's from the last word: (words, had_possessive)."""
    if toks and re.search(r"['’]s$", toks[-1]) and len(toks[-1]) > 2: return toks[:-1] + [re.sub(r"['’]s$", "", toks[-1])], True
    return list(toks), False
EXT = {"tif": "tiff", "jpg": "jpeg", "htm": "html", "yml": "yaml", "mpg": "mpeg", "tgz": "tar.gz"}   # equivalent file extensions
def ext_alike(ds, fs):
    k = lambda toks: re.sub(r"\.(" + "|".join(map(re.escape, EXT)) + r")\b", lambda m: "." + EXT[m.group(1)], " ".join(toks))
    return len(ds) == len(fs) and k(ds) == k(fs) != " ".join(ds)
_EXTRA_NAMES: set = set()


def load_name_lexicon(names):
    """Add person-name words (lower case) that gender-guesser does not know, e.g. surnames or first names used in your
    prompts. `names` is an iterable of words or a path to a JSON list. Used only for names that are NOT in a clip's entity
    list (see docs/RELAXED.md, rule E)."""
    import json, os
    if isinstance(names, (str, os.PathLike)):
        with open(names, encoding="utf-8") as fh:
            names = json.load(fh)
    _EXTRA_NAMES.update(w.lower() for w in names)
    _names.cache_clear()


@functools.lru_cache(maxsize=None)
def _names():
    try:
        import gender_guesser.detector as gg
    except ImportError as e:  # pragma: no cover
        raise ImportError("relaxed scoring needs the optional extra: pip install 'amend-va[relaxed]'") from e
    return gg.Detector(case_sensitive=False), set(_EXTRA_NAMES)


def known_name(w):
    """first name in gender-guesser's list (~40k names), or a word added with load_name_lexicon()."""
    d, lex = _names()
    return w in lex or d.get_gender(w) != "unknown"
def unlisted_name(ds, fs, intended, ents):
    """A name not in the entity list: every corrected word is capitalised somewhere mid-sentence in the intended text and is not
    part of a non-person entity (brand, place, code term ...); the draft must sound the same WITH vowels (sound_key equal)."""
    if not ds or not fs or len(fs) > 3: return False
    other = " ".join(normalize(e) for e, t in ents if t != NAME_T).split()
    for w in fs:
        if w in other or not re.search(r"[a-z]", w) or not known_name(w): return False
        W_ = re.escape(w[0].upper() + w[1:]); it = intended.replace("’", "'")
        mid = re.search(r"(?<![.!?:\n]\s)(?<!^)\b" + W_ + r"\b", it, flags=re.M)
        own_line = re.search(r"^\s*(?:[-–—]\s*)?(?:[A-Z][a-z]+\s+){0,2}" + W_ + r"(?:'s)?\s*[,.!]?\s*$", it, flags=re.M)   # sign-off / greeting line
        if not (mid or own_line): return False
    return "".join(sound_key(w) for w in ds) == "".join(sound_key(w) for w in fs)
def entity_alike(ds, fs, ents, intended=""):
    (ds, pd_), (fs, pf) = _poss(ds), _poss(fs)
    if pd_ != pf: return False
    for e, t in ents:
        et = normalize(e).split()
        if t == NAME_T and sub_of(fs, et) and name_alike(ds, fs): return True
        if t == EMAIL_T and (fs == et or "".join(fs) == "".join(et)) and email_alike(ds, e): return True
    return bool(intended) and unlisted_name(ds, fs, intended, ents)

# ---- the four acceptance tests
def same_letters(ds, fs):
    a, b = " ".join(ds), " ".join(fs)
    if not (a or b) or re.search(r"\d", a + b): return False
    if a.count("'") > b.count("'"): return False                  # an added apostrophe is wrong: shop'sales.com
    k = lambda t: re.sub(r"[^a-z]", "", deacc(wn(t) if re.fullmatch(r"[a-z ]+", t) else t).lower())   # plain words: all right = alright
    return k(a) != "" and k(a) == k(b)
def numsig(toks): return re.findall(r"\d+(?:\.\d+)?", wn(" ".join(toks)).replace(",", ""))
def in_text(d, a, b, text, fs=()):
    """Numbers: a span with digits passes only if its numeric value equals the correction's (10 bucks = $10, but
    $2,650 != $26.50 even though both can be read from 'twenty six fifty')."""
    if re.search(r"\d", " ".join(d[a:b]) + " ".join(fs)) and numsig(d[a:b]) != numsig(fs): return False
    ctx = " ".join(d[max(0, a - 1):min(len(d), b + 1)])
    w = wn(ctx)
    if w.strip() == "" or len(w.split()) < 2: return False
    if w in wn(text): return True
    if not re.fullmatch(r"[a-z ]+", ctx): return False               # spacing rule: plain words only (no digits, symbols, apostrophes)
    # spacing ignored ("All right" written, "Alright" spoken): some run of whole words in the text has the same
    # letters once spaces are dropped. Whole words only, so a match never starts or ends inside a word.
    k, tt = w.replace(" ", ""), wn(text).split()                  # (whisper-normalised, so "first" = "1st" on both sides)
    n = len(w.split())
    return any("".join(tt[i:i + m]) == k for m in range(max(1, n - 2), n + 3) for i in range(len(tt) - m + 1))

FILLERS = ["um", "umm", "ummm", "uh", "uhh", "uhm", "uhmm", "er", "err", "erm", "ah", "ahh", "eh", "hmm", "hmmm", "hm", "mm", "mmm", "mhm",
           "mm-hmm", "mmhmm", "uh-huh", "uh huh", "mm hmm", "like", "so", "okay", "ok", "oh", "well", "right", "alright", "anyway", "anyways",
           "oh and", "okay so", "ok so", "kind of", "sort of", "kinda", "sorta", "basically", "actually", "literally", "i guess", "you know",
           "i mean", "you see", "you know what i mean", "if that makes sense", "let's see", "let me see", "let me think", "or something",
           "or whatever", "and stuff", "and everything"]
_PH = sorted({tuple(p.split()) for p in FILLERS}, key=len, reverse=True)
def only_fillers_or_repeat(d, a, b):
    """mode='fillers': a kept stretch the judge deleted is free only if it is filler words or a stutter repeat of the next/previous words."""
    ds = [re.sub(r"[^\w'-]", "", w) for w in d[a:b]]; n = b - a
    if d[a:b] == d[b:b + n] or d[a:b] == d[max(0, a - n):a]: return True
    i = 0
    while i < len(ds):
        for p in _PH:
            if tuple(ds[i:i + len(p)]) == p: i += len(p); break
        else: return False
    return True
WEB = re.compile(r"@|[a-z0-9]\.(?:com|org|net|io|dev|co|gov|edu|app|ai|us|me)\b")
def relaxed_char_edits(draft, fixed, spoken, intended, ents=(), why=False, mode="spoken", spans=False):
    """-> (relaxed_edits, chars, strict_edits[, list of (draft words, corrected words, reason)])"""
    E, C = char_edits(draft, fixed)
    d, f = normalize(draft).split(), normalize(fixed).split()
    tgt, log = [], []
    for op, a, b, x, y in difflib.SequenceMatcher(None, d, f, autojunk=False).get_opcodes():
        if op == "equal": tgt += f[x:y]; continue
        ds, fs = d[a:b], f[x:y]; r = None
        jd, jf = " ".join(ds), " ".join(fs)
        web = bool(WEB.search(jf)) and (not WEB.search(jd) or ("@" in jf and "@" not in jd) or bool(SPOKEN_SYM & set(ds)))  # correction writes an email/URL the draft left (partly) in spoken form
        longer = bool(ds) and bool(fs) and len(re.sub(r"[^a-z0-9]", "", jf)) > len(re.sub(r"[^a-z0-9]", "", jd)) + 3  # judge adds words the tool left out
        if longer: web = True                                       # (blocks S/I: keeping the tool's words must not forgive the missing ones)
        if not web and in_text(d, a, b, spoken, fs) and (mode == "spoken" or fs or only_fillers_or_repeat(d, a, b)): r = "S spoken"
        elif not web and in_text(d, a, b, intended, fs): r = "I intended"
        elif same_letters(ds, fs): r = "F same letters"
        elif ds and fs and entity_alike(ds, fs, ents, intended): r = "E sound-alike entity"
        elif ext_alike(ds, fs): r = "X same file type"
        tgt += ds if r else fs
        log.append((" ".join(ds), " ".join(fs), r or "counted", a, b) if spans else (" ".join(ds), " ".join(fs), r or "counted"))
    e = min(E, char_edits(" ".join(d), " ".join(tgt))[0]) if any(l[2] != "counted" for l in log) else E
    return (e, C, E, log) if why else (e, C, E)



def summarise(rows):
    """Pool per-draft results into set-level scores.

    rows: iterable of dicts with keys
      strict_votes / relaxed_votes: lists of per-judge edit counts (one per judge) for ZER, and
      strict_edits / relaxed_edits / chars: the AMEND judge's counts for AMEND.
    A draft is right when at least half the judges plus one (3 of 5) have 0 edits.
    Returns dict(zer, zer_relaxed, amend, amend_relaxed) as fractions."""
    rows = list(rows)
    if not rows:
        return {"zer": 0.0, "zer_relaxed": 0.0, "amend": 0.0, "amend_relaxed": 0.0}
    need = lambda v: len(v) // 2 + 1
    right = lambda v: sum(1 for e in v if e == 0) >= need(v)
    chars = sum(r["chars"] for r in rows)
    return {"zer": sum(right(r["strict_votes"]) for r in rows) / len(rows),
            "zer_relaxed": sum(right(r["relaxed_votes"]) for r in rows) / len(rows),
            "amend": sum(r["strict_edits"] for r in rows) / chars if chars else 0.0,
            "amend_relaxed": sum(r["relaxed_edits"] for r in rows) / chars if chars else 0.0}
