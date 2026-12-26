"""Relaxed ZER / AMEND for a set of drafts, from judge corrections you already have (no LLM calls).

Input CSV, one row per draft:
  draft            the dictation tool's output
  spoken_text      verbatim transcript of what the speaker said
  intended_text    what the speaker meant to write
  entities         optional JSON list of [text, type] pairs, e.g. [["Rohit", "person_name"], ["rohit.k@example.com",
                   "email_or_url_or_handle"], ["Kubernetes", "brand_or_product"]]
  <judge>_fixed    one column per judge: that judge's corrected text (the `fixed` output of amend.score)

    python examples/relaxed_score.py drafts.csv --judges opus gpt gemini muse kimi --amend-judge opus -o per_draft.csv

ZER (strict and relaxed): a draft is right when a majority of judges (3 of 5) have 0 edits.
AMEND (strict and relaxed): the --amend-judge's character edits pooled over all drafts / its corrected-text characters.
"""
import argparse
import json

import pandas as pd

from amend.relaxed import load_name_lexicon, relaxed_char_edits, summarise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--judges", nargs="+", required=True, help="judge names; the CSV needs a <judge>_fixed column for each")
    ap.add_argument("--amend-judge", required=True, help="the judge whose edits give AMEND")
    ap.add_argument("--names", help="optional JSON list of extra person-name words (see load_name_lexicon)")
    ap.add_argument("--mode", default="spoken", choices=["spoken", "fillers"])
    ap.add_argument("-o", "--out", help="per-draft CSV with strict and relaxed edits per judge")
    a = ap.parse_args()
    if a.names:
        load_name_lexicon(a.names)
    df = pd.read_csv(a.csv, keep_default_na=False)
    rows, out = [], []
    for _, r in df.iterrows():
        ents = [tuple(e) for e in json.loads(r["entities"])] if r.get("entities") else []
        rec, sv, rv = {}, [], []
        for j in a.judges:
            e, c, E = relaxed_char_edits(r["draft"], r[f"{j}_fixed"], r["spoken_text"], r["intended_text"], ents, mode=a.mode)
            rec[f"{j}_strict"], rec[f"{j}_relaxed"] = E, e
            sv.append(E); rv.append(e)
            if j == a.amend_judge:
                rec["chars"] = c
        rows.append(dict(strict_votes=sv, relaxed_votes=rv, strict_edits=rec[f"{a.amend_judge}_strict"],
                         relaxed_edits=rec[f"{a.amend_judge}_relaxed"], chars=rec["chars"]))
        out.append(rec)
    s = summarise(rows)
    print(f"drafts {len(rows)}  ZER {100 * s['zer']:.2f}%  relaxed ZER {100 * s['zer_relaxed']:.2f}%  "
          f"AMEND {100 * s['amend']:.3f}%  relaxed AMEND {100 * s['amend_relaxed']:.3f}%")
    if a.out:
        pd.concat([df, pd.DataFrame(out)], axis=1).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
