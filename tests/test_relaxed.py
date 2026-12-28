"""Relaxed AMEND rules, one synthetic case per rule (see docs/RELAXED.md)."""
import pytest

pytest.importorskip("whisper_normalizer")
pytest.importorskip("gender_guesser")

from amend.relaxed import relaxed_char_edits, summarise  # noqa: E402

NAME, EMAIL = "person_name", "email_or_url_or_handle"


def rx(draft, fixed, spoken, intended, ents=(), **kw):
    relaxed, chars, strict = relaxed_char_edits(draft, fixed, spoken, intended, ents, **kw)
    assert relaxed <= strict
    return relaxed, strict


def test_identical_draft_is_zero():
    assert rx("See you at noon.", "See you at noon.", "see you at noon", "See you at noon.") == (0, 0)


def test_S_filler_that_was_said_is_free():
    # the speaker said "like"; the judge deleted it; relaxed: free
    r, s = rx("It was like really late.", "It was really late.", "it was like really late", "It was really late.")
    assert s > 0 and r == 0


def test_S_filler_not_said_still_counts():
    # the draft adds "like" that nobody said
    r, s = rx("It was like really late.", "It was really late.", "it was really late", "It was really late.")
    assert s > 0 and r == s


def test_S_spacing_all_right_alright():
    r, s = rx("Alright, see you then.", "All right, see you then.", "all right see you then", "All right, see you then.")
    assert r == 0


def test_I_same_as_intended_frees_a_judge_over_edit():
    r, s = rx("Book the table for four people.", "Book the table for four.", "book the table for four people",
              "Book the table for four people.")
    assert r == 0


def test_wrong_word_counts():
    r, s = rx("The weight was long.", "The wait was long.", "the wait was long", "The wait was long.")
    assert s > 0 and r == s


def test_F_same_letters_spacing_and_symbols():
    r, s = rx("Open the check ins table.", "Open the check_ins table.", "open the check ins table", "Open the check_ins table.")
    assert r == 0


def test_F_never_for_digits():
    # a split number is a different number
    r, s = rx("Call extension 12 34.", "Call extension 1234.", "call extension twelve thirty four", "Call extension 1234.")
    assert s > 0 and r == s


def test_numbers_value_must_match():
    # "$12.50" written as a time "12:50" still counts
    r, s = rx("It costs 12:50.", "It costs $12.50.", "it costs twelve fifty", "It costs $12.50.")
    assert s > 0 and r == s


def test_E_listed_name_sound_alike_is_free():
    r, s = rx("Ask Rohitt to join.", "Ask Rohit to join.", "ask rohit to join", "Ask Rohit to join.", [("Rohit", NAME)])
    assert s > 0 and r == 0


def test_E_no_voicing_swap():
    # t/d swap is not a sound-alike: Brad vs Brat
    r, s = rx("Ask Brat to join.", "Ask Brad to join.", "ask brad to join", "Ask Brad to join.", [("Brad", NAME)])
    assert s > 0 and r == s


def test_E_email_username_respelled_is_free_domain_exact():
    ok, s1 = rx("Mail rohitt.k@example.com today.", "Mail rohit.k@example.com today.", "mail rohit dot k at example dot com today",
                "Mail rohit.k@example.com today.", [("rohit.k@example.com", EMAIL)])
    bad, s2 = rx("Mail rohit.k@exampel.com today.", "Mail rohit.k@example.com today.", "mail rohit dot k at example dot com today",
                 "Mail rohit.k@example.com today.", [("rohit.k@example.com", EMAIL)])
    assert ok == 0 and bad == s2 > 0


def test_email_in_spoken_form_always_counts():
    r, s = rx("Mail rohit dot k at example.com today.", "Mail rohit.k@example.com today.",
              "mail rohit dot k at example dot com today", "Mail rohit.k@example.com today.", [("rohit.k@example.com", EMAIL)])
    assert s > 0 and r == s


def test_brand_misspelling_counts():
    r, s = rx("Deploy it on Kubernetis.", "Deploy it on Kubernetes.", "deploy it on kubernetes", "Deploy it on Kubernetes.",
              [("Kubernetes", "brand_or_product")])
    assert s > 0 and r == s


def test_X_equivalent_file_extension():
    r, s = rx("Attach photo12.tif please.", "Attach photo12.tiff please.", "attach photo twelve dot tiff please",
              "Attach photo12.tiff please.")
    assert r == 0


def test_left_out_words_are_never_freed():
    r, s = rx("Send it.", "Send the signed contract to Dana by Friday.", "send the signed contract to dana by friday",
              "Send the signed contract to Dana by Friday.")
    assert s > 0 and r == s


def test_fillers_mode_counts_a_kept_false_start():
    args = ("I was going to I will call you.", "I will call you.", "i was going to i will call you", "I will call you.")
    assert rx(*args)[0] == 0                       # default: said, so free
    assert rx(*args, mode="fillers")[0] > 0        # fillers mode: only fillers and stutters are free


def test_why_explains_each_change():
    out = relaxed_char_edits("It was like really late.", "It was really late.", "it was like really late",
                             "It was really late.", why=True)
    assert out[3] == [("like", "", "S spoken")]


def test_summarise_three_of_five():
    rows = [dict(strict_votes=[0, 0, 0, 1, 1], relaxed_votes=[0, 0, 0, 0, 1], strict_edits=0, relaxed_edits=0, chars=10),
            dict(strict_votes=[0, 0, 1, 1, 1], relaxed_votes=[0, 0, 0, 1, 1], strict_edits=4, relaxed_edits=0, chars=30)]
    s = summarise(rows)
    assert s["zer"] == 0.5 and s["zer_relaxed"] == 1.0 and s["amend"] == 0.1 and s["amend_relaxed"] == 0.0
