from src.data import END, START, Vocab, clean_caption, with_start_end


def test_clean_caption_matches_the_2024_preprocess():
    assert clean_caption("A man's  RED bike, parked.\n") == "a mans red bike parked"
    assert with_start_end("a dog") == "[start] a dog [end]"


def test_vocab_like_textvectorization():
    texts = ["[start] a dog [end]", "[start] a cat [end]", "[start] a dog runs [end]"]
    v = Vocab.build(texts, max_size=6)
    assert v.words[:2] == ["", "[UNK]"]
    assert len(v) == 6                        # max_size counts padding and [UNK]
    assert v.words[2:5] == ["[end]", "[start]", "a"]  # count 3 each, ties alphabetical
    assert v.encode("[start] a bird [end]", length=6) == [3, 4, 1, 2, 0, 0]  # OOV -> 1, padded with 0
    assert v.encode("[start] a dog [end]", length=2) == [3, 4]               # truncated


def test_vocab_min_count_and_decode(tmp_path):
    v = Vocab.build(["x y y z z z"], min_count=2)
    assert v.words == ["", "[UNK]", "z", "y"]
    v = Vocab.build([with_start_end("a dog runs")])
    ids = v.encode(with_start_end("a dog runs")) + [0, 0]
    assert v.decode(ids) == "a dog runs"
    v.save(tmp_path / "vocab.json")
    assert Vocab.load(tmp_path / "vocab.json").words == v.words
    assert START in v.index and END in v.index
