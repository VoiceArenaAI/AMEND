# Relaxed AMEND and relaxed ZER

Relaxed AMEND and relaxed ZER are supporting scores next to AMEND and ZER. They use the **same judge outputs**, so no new
LLM call is needed. They differ in one way: a change the judge made is **not counted** when the tool's words were already
the same as what the speaker **said** or **meant**, or differ only in ways a reader would not call an error.

Strict ZER stays the ranking metric. The relaxed scores answer a second question: *how many drafts were wrong in a way the
speaker would actually object to?*

## Why

The judge returns the minimum edit that makes a draft serve the intended text. That is the right target for AMEND, but it
also edits things the speaker did say or did mean:

- a filler the speaker really said ("it was **like** really late"): the judge deletes it;
- a word the speaker said that differs from the prompt they were reading;
- spacing or symbols only (`check ins` vs `check_ins`, `All right` vs `Alright`, `Cafe` vs `Café`);
- a person's name that sounds the same and is spelled another common way (`Rohitt` vs `Rohit`, `Sofia` vs `Sophia`);
- an equivalent file extension (`photo12.tif` vs `photo12.tiff`).

Strict scoring counts all of these. Relaxed scoring forgives exactly these cases and keeps everything else counted.

## Inputs (per draft)

| Input | Meaning |
|---|---|
| `draft` | the tool's output |
| `fixed` | one judge's corrected text (the `fixed` field returned by `amend.score`) |
| `spoken` | verbatim transcript of what the speaker said |
| `intended` | what the speaker meant to write |
| `ents` | optional list of `(text, type)` entities in the dictation. Types used: `person_name`, `email_or_url_or_handle`. Any other type (brand, place, product, code term ...) is kept exact. |

## How it is calculated

1. **Normalise** `draft` and `fixed` exactly as AMEND does (`amend.metric.normalize`: NFKC, lower case, sentence
   punctuation at word edges removed).
2. **Align** the two word sequences (`difflib.SequenceMatcher`, word level). Every non-equal block is one *change*: the
   draft's words `ds` and the judge's words `fs`.
3. For each change, run the tests below **in order**. If one passes, the change is **free**: the draft's words are put back
   into the corrected text. If none passes, the judge's words stay (the change counts).
4. **Relaxed edits** = `char_edits(draft, corrected text with the free changes put back)`, never more than the strict edits.
   The denominator (characters in the judge's corrected text) is unchanged.

### The tests

| Rule | A change is free when ... | Example (draft → judge) |
|---|---|---|
| **S** same as spoken | the draft's words, with one word of context on each side, occur in the spoken transcript. Numbers and spellings are unified with Whisper's English normaliser ("nine gigs" = "9 gigs"). | "it was **like** really late" → deleted, and the speaker said "like" |
| **I** same as intended | the same test against the intended text (catches judge over-edits). | "for four **people**" → "for four", intended has "people" |
| **F** same letters | the two spans are equal once spaces, case, accents and symbols are ignored. | `check ins` → `check_ins`; `Cafe` → `Café` |
| **E** sound-alike entity | the corrected words are (part of) a **person name** or an **email username / @handle** in `ents`, and the draft's words have the same consonant skeleton: vowels ignored, spelling-only differences folded (double letters, c/k/q, ph/f, x/ks, silent letters), spaces ignored, **no** voiced/unvoiced swaps (t/d, b/p, f/v, g/k). | `Rohitt` → `Rohit`; `Jaxon` → `Jackson` |
| **E** unlisted name | a word not in `ents` counts as a name when it is capitalised mid-sentence (or on its own greeting/sign-off line) in the intended text, is not part of a non-person entity, and is a known first name (gender-guesser) or a word added with `load_name_lexicon()`. The draft must sound the same **with vowels kept**. A trailing possessive `'s` is ignored. | `Sofia` → `Sophia`; `Ana` → `Anna` |
| **X** same file type | equivalent extensions: tif = tiff, jpg = jpeg, yml = yaml, htm = html, mpg = mpeg, tgz = tar.gz. | `photo12.tif` → `photo12.tiff` |

Small extra rules inside S, I and F:

- **Spacing:** S and I ignore spaces between plain words (whole words only, never with digits or symbols).
- **Same word:** "all right" = "alright".

### Guards: always counted

- **Numbers:** S and I accept a span with digits only when its numeric value equals the correction's. `10 bucks` = `$10`,
  but `$2,650` ≠ `$26.50`, and a price written as a time (`12:50` for `$12.50`) counts. F never applies to digits (a split
  or joined number is a different number).
- **Emails and web addresses in spoken form:** `rohit dot k at example.com` for `rohit.k@example.com` always counts
  (any of dot / at / underscore / dash / hyphen / slash written as a word, or a missing `@`). E never respells it.
- **Email domains, URLs, brands, places, products, code terms** stay exact. Only person names and email usernames / handles
  may be respelled. `exampel.com` for `example.com` counts; `Kubernetis` counts.
- **Left-out words:** S and I never free a change where the correction is more than 3 letters longer than the draft's words
  (the tool dropped content).
- **Added apostrophe:** F never accepts a draft that adds an apostrophe (`shop'sales.com`).
- Still counted in general: wrong words, wrong numbers, invented or changed content, meaningful words dropped, repeated
  output.

### Stricter variant: `mode="fillers"`

With `mode="fillers"`, when the judge **deleted** a stretch the tool kept, S frees it only if it is filler words (um, uh,
like, so, you know, kind of, I mean, ...) or a stutter repeat. A kept false start ("I was going to I will call you") or a
kept self-correction counts. Rankings barely change between the two modes; the default is `mode="spoken"`.

## Scores

For a set of drafts and a panel of judges (we use 5):

```
relaxed ZER   = share of drafts where at least 3 of the 5 judges have 0 relaxed edits
relaxed AMEND = sum of the AMEND judge's relaxed edits / sum of its corrected-text characters   (pooled)
```

This is the same shape as strict ZER (5-judge consensus) and strict AMEND (one judge, pooled). Relaxed ≥ strict for ZER and
relaxed ≤ strict for AMEND, always. `amend.relaxed.summarise()` computes all four numbers.

## Usage

```bash
pip install "amend-va[relaxed]"
```

```python
from amend import score, relaxed_char_edits

r = score(pred=draft, intended=intended, spoken=spoken)            # the usual judge call (strict)
relaxed, chars, strict = relaxed_char_edits(draft, r["fixed"], spoken, intended,
                                            ents=[("Rohit", "person_name")])
```

`why=True` adds a list of `(draft words, judge words, reason)` per change, where reason is `S spoken`, `I intended`,
`F same letters`, `E sound-alike entity`, `X same file type` or `counted`.

For a whole set, from judge outputs you already have:

```bash
python examples/relaxed_score.py examples/relaxed_sample.csv --judges a b c --amend-judge a
# drafts 3  ZER 0.00%  relaxed ZER 66.67%  AMEND 17.308%  relaxed AMEND 5.769%
```

Optional: `load_name_lexicon(["okafor", "nakamura", ...])` or a JSON file adds person-name words that gender-guesser does
not know (surnames, rarer first names), for names that are not in a draft's entity list.

## What was tried and not used

- **A blanket "sounds the same" rule for all words** (vowels kept). Too loose: it forgave sink/sync, real/reel,
  you're/your, `$850` vs `$8.50` and misspelled product names. Sound-alikes are limited to person names and email
  usernames / handles.
- **Metaphone for names.** Too loose (it ignores consonant structure). The consonant-skeleton rule above is used instead.

## Checks we ran

- Strict edits re-computed inside `relaxed_char_edits` equal the stored judge edit counts for every draft and judge, so
  strict ZER and AMEND reproduce exactly.
- On a US English board of 757 dictations and 27 systems, every system's relaxed ZER is at or above its strict ZER and
  relaxed AMEND at or below strict; nothing else in the pipeline changes.
- On 409 failed drafts that two human reviewers checked by hand, the scorer cleared 128. The reviewers agreed with 107 of
  them; the other 21 were name/email sound-alikes and a said self-correction, which this policy accepts by design. The
  extra drafts the reviewers cleared were mainly misspelled brands and wrong words, which the scorer keeps counting.
