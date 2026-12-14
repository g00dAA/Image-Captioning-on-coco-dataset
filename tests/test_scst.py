"""SCST (src.scst) and its CIDEr-D reward (src.cider_reward), on CPU with toy models. SCST was never run on COCO."""
import numpy as np
import pytest
import torch

from src.cider_reward import CiderD
from src.data import DATA_DIR, END, KARPATHY_FILE, START, Vocab
from src.models.transformer import CaptionTransformer
from src.scst import advantages, policy_logprobs, sample_captions, scst_loss, sequence_logprobs
from tests.test_decode import toy_model

REFS = {
    1: ["a man riding a wave on top of a surfboard", "a surfer rides a large wave in the ocean",
        "a person surfing on a wave"],
    2: ["two dogs playing with a frisbee in the grass", "a couple of dogs running on a field",
        "dogs chase a frisbee on a lawn", "two brown dogs in a park"],
    3: ["a plate of food with broccoli and rice", "a white plate topped with meat and vegetables"],
    4: ["a red double decker bus driving down a street", "a bus on a city street",
        "a large red bus parked next to a sidewalk", "a double decker bus on the road", "the bus is red"],
    5: ["a cat sitting on a laptop keyboard", "a cat lying on a computer", "a grey cat on a desk next to a laptop"],
}
CANDIDATES = {1: "a man riding a wave on top of a surfboard",   # identical to a reference
              2: "two dogs playing in the grass",
              3: "",                                            # empty
              4: "bus bus bus bus",                             # one word repeated
              5: "a zebra [UNK] on a laptop"}                   # words that no reference has
VOCAB = Vocab.build(["[start] a b c d e f g [end]"])


def pycocoevalcap_cider(refs, candidates):
    from pycocoevalcap.cider.cider import Cider
    _, scores = Cider().compute_score(refs, {i: [candidates[i]] for i in refs})
    return np.asarray(scores)                                   # in the order of refs


def test_cider_d_equals_pycocoevalcap():
    ids = list(REFS)
    got = CiderD(REFS)(ids, [CANDIDATES[i] for i in ids])
    np.testing.assert_allclose(got, pycocoevalcap_cider(REFS, CANDIDATES), rtol=1e-9, atol=1e-12)
    assert got[2] == 0.0 and got[0] == got.max()


def test_cider_d_scores_each_caption_on_its_own():
    scorer = CiderD(REFS)
    ids = [2, 1, 2, 2, 5]
    caps = ["two dogs playing in the grass", "a surfer on a wave", "a dog", "two dogs playing in the grass",
            "a cat on a laptop"]
    together = scorer(ids, caps)
    alone = np.array([scorer([i], [c])[0] for i, c in zip(ids, caps)])
    np.testing.assert_allclose(together, alone, rtol=1e-12)
    assert together[0] == together[3]


@pytest.mark.skipif(not (DATA_DIR / KARPATHY_FILE).exists(), reason="needs the Karpathy split")
def test_cider_d_equals_pycocoevalcap_on_coco_captions():
    from src.data import clean_caption, load_karpathy
    val = load_karpathy()["val"][:500]
    refs = {im.cocoid: [clean_caption(c) for c in im.captions] for im in val}
    ids = list(refs)
    # half the candidates are one of the image's own references, half a reference of another image
    candidates = {i: refs[i][j % len(refs[i])] if j % 2 == 0 else refs[ids[(j + 1) % len(ids)]][0]
                  for j, i in enumerate(ids)}
    got = CiderD(refs)(ids, [candidates[i] for i in ids])
    np.testing.assert_allclose(got, pycocoevalcap_cider(refs, candidates), rtol=1e-9, atol=1e-12)


def small_transformer(max_len):
    torch.manual_seed(0)
    return CaptionTransformer(len(VOCAB), feat_dim=16, feat_tokens=5, d_model=32, num_heads=4, enc_layers=1,
                              dec_layers=2, ffn_dim=64, max_len=max_len).eval()


@pytest.mark.parametrize("model", ["keras2024", "transformer"])
def test_sampled_logprobs_equal_teacher_forcing(model):
    m = toy_model(VOCAB, max_len=8, seed=3) if model == "keras2024" else small_transformer(8)
    memory = m.encode(torch.randn(6, 5, 16)).repeat_interleave(4, dim=0)
    tokens, logp = sample_captions(m, memory, VOCAB, 8, torch.Generator().manual_seed(0))
    teacher, mask = sequence_logprobs(m, memory, tokens, VOCAB)
    torch.testing.assert_close(teacher, logp, atol=1e-5, rtol=1e-5)
    start, end = VOCAB.index[START], VOCAB.index[END]
    assert (tokens[:, 0] == start).all() and tokens.shape[1] <= 8
    for row, mask_row in zip(tokens.tolist(), mask.tolist()):
        generated = row[1:]
        n = generated.index(end) + 1 if end in generated else len(generated)
        assert all(t not in (Vocab.PAD, start) for t in generated[:n])
        assert all(t == Vocab.PAD for t in generated[n:])
        assert mask_row == [True] * n + [False] * (len(generated) - n)


def test_samples_follow_the_policy():
    m = toy_model(VOCAB, max_len=4, seed=4)
    with torch.no_grad():
        m.decoder.out.weight.div_(8)                             # flatter than toy_model's: many likely tokens
    memory = m.encode(torch.randn(1, 5, 16)).expand(20000, -1, -1)
    tokens, _ = sample_captions(m, memory, VOCAB, 4, torch.Generator().manual_seed(1))
    with torch.no_grad():
        probs = policy_logprobs(m.decode_step_logits(tokens[:1, :1], memory[:1])[:, -1], VOCAB).exp()[0]
    freq = torch.bincount(tokens[:, 1], minlength=len(VOCAB)).float() / len(tokens)
    torch.testing.assert_close(freq, probs, atol=0.015, rtol=0)  # 20,000 samples: standard error below 0.004
    assert freq[Vocab.PAD] == 0 and freq[VOCAB.index[START]] == 0


def test_advantages():
    r = np.array([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    np.testing.assert_allclose(advantages(r, "mean"), [[-1.5, 0.0, 1.5], [0.0, 0.0, 0.0]])
    np.testing.assert_allclose(advantages(r, "greedy", np.array([2.0, 6.0])), [[-1, 0, 1], [-1, -1, -1]])
    with pytest.raises(ValueError):
        advantages(r[:, :1], "mean")


def test_scst_loss_needs_eval_mode():
    m = toy_model(VOCAB, max_len=6).train()
    with pytest.raises(ValueError):
        scst_loss(m, torch.randn(2, 5, 16), [0, 1], VOCAB, lambda ids, caps: np.zeros(len(caps)))


@pytest.mark.parametrize("baseline", ["mean", "greedy"])
def test_scst_raises_the_reward_of_a_toy_model(baseline):
    """Reward: the share of the caption's words that are "a". SCST should learn to say only "a". (A wrong sign in the
    loss would lower the reward instead.)"""
    m = toy_model(VOCAB, max_len=6, seed=5)
    with torch.no_grad():
        m.decoder.out.weight.div_(8)
    feats = torch.randn(8, 5, 16, generator=torch.Generator().manual_seed(2))

    def reward(ids, caps):
        return np.array([c.split().count("a") / max(1, len(c.split())) for c in caps])

    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    gen = torch.Generator().manual_seed(0)
    history = []
    for _ in range(40):
        loss, stats = scst_loss(m, feats, list(range(8)), VOCAB, reward, samples=4, baseline=baseline,
                                generator=gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(stats["sample_reward"])
    assert history[0] < 0.2 and np.mean(history[-5:]) > 0.9      # measured: 0.05 at the start, then 0.99-1.0
