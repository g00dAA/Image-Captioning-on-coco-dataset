"""Hand-made cases for src.evaluate. They need Java (PTB tokenizer, METEOR) and are skipped without it."""
import shutil

import pytest

from src.evaluate import CiderEvaluator, copied_share, score_captions

pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="pycocoevalcap needs Java")

REFS = {
    1: ["A man riding a wave on top of a surfboard.", "A surfer rides a large wave in the ocean.",
        "A person on a surfboard riding a wave.", "A man surfing on a big blue wave.",
        "Surfer in a wetsuit riding an ocean wave."],
    2: ["A plate of food with broccoli and rice.", "A white plate topped with rice and broccoli.",
        "Broccoli and rice on a dinner plate.", "A meal of chicken, rice and broccoli on a plate.",
        "Some food is on a plate on a table."],
    3: ["A red double decker bus driving down a street.", "A double decker bus on a city street.",
        "A large red bus parked by the curb.", "A tour bus drives down the road in the city.",
        "A red bus with two levels on a street."],
    4: ["Two cats sleeping on a couch.", "A pair of cats curled up on a sofa.",
        "Two kittens are asleep on the couch.", "Cats napping together on a gray couch.",
        "Two cats lying on a living room sofa."],
}
EXACT = {i: r[0] for i, r in REFS.items()}  # each prediction equals one of its references


def test_exact_copy_scores_maximum_where_defined():
    m, per = score_captions(EXACT, REFS)
    # Every n-gram of the prediction is in a reference of the same length: BLEU = 1 and ROUGE-L = 1.
    for k in ["BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L"]:
        assert m[k] == pytest.approx(1.0, abs=1e-6), k
    assert set(per["CIDEr"]) == set(REFS)
    assert m["CIDEr"] == pytest.approx(sum(per["CIDEr"].values()) / len(REFS))


def test_unrelated_captions_score_low():
    unrelated = {i: "a pink elephant playing the violin in space" for i in REFS}
    m, _ = score_captions(unrelated, REFS)
    exact, _ = score_captions(EXACT, REFS)
    assert m["CIDEr"] < 0.1 < exact["CIDEr"]
    assert m["BLEU-4"] < 0.01 and m["METEOR"] < exact["METEOR"]


def test_image_ids_are_aligned():
    # Swap the captions of images 1 and 2: those two drop, images 3 and 4 keep their exact-copy scores.
    swapped = dict(EXACT)
    swapped[1], swapped[2] = EXACT[2], EXACT[1]
    _, per_exact = score_captions(EXACT, REFS)
    _, per_swapped = score_captions(swapped, REFS)
    for i in (1, 2):
        assert per_swapped["CIDEr"][i] < 0.2 * per_exact["CIDEr"][i]
    for i in (3, 4):
        assert per_swapped["CIDEr"][i] == pytest.approx(per_exact["CIDEr"][i])
        assert per_swapped["ROUGE-L"][i] == pytest.approx(1.0)


def test_input_order_does_not_matter():
    _, per_a = score_captions(EXACT, REFS)
    _, per_b = score_captions(dict(reversed(list(EXACT.items()))), dict(reversed(list(REFS.items()))))
    for metric in per_a:
        for i in REFS:
            assert per_a[metric][i] == pytest.approx(per_b[metric][i]), (metric, i)


def test_empty_caption_does_not_crash():
    preds = dict(EXACT)
    preds[4] = ""
    m, per = score_captions(preds, REFS)
    assert per["CIDEr"][4] == 0.0 and per["CIDEr"][1] > 0


def test_mismatched_images_raise():
    with pytest.raises(ValueError):
        score_captions({1: "a surfer"}, REFS)


def test_copied_share():
    preds = {1: "A man riding a wave on top of a surfboard", 2: "something never seen"}
    assert copied_share(preds, ["a man riding a wave on top of a surfboard."]) == 0.5


def test_cider_evaluator_matches_score_captions():
    preds = dict(EXACT)
    preds[2] = "a plate with rice"
    ev = CiderEvaluator(REFS)
    assert ev(preds) == pytest.approx(score_captions(preds, REFS)[0]["CIDEr"])
    assert ev(EXACT) == pytest.approx(score_captions(EXACT, REFS)[0]["CIDEr"])
