from talking_head.chunking import SpeechChunker, clean_for_speech


def test_clean_for_speech_strips_markdown() -> None:
    assert clean_for_speech("**Hello** `world`   *now*!") == "Hello world now!"


def test_clean_for_speech_strips_stage_direction_lines() -> None:
    raw = "Hey there!\n\n*turns to audience*\n\nCoffee wins.\n*grins*"
    assert clean_for_speech(raw) == "Hey there! Coffee wins."


def test_chunker_emits_eagerly_on_first_sentence() -> None:
    chunker = SpeechChunker()
    emitted: list[str] = []
    for token in ["Oh, ", "you ", "look ", "tired. ", "Eat ", "some ", "soup!"]:
        emitted.extend(chunker.push(token))
    rem = chunker.flush()
    if rem:
        emitted.append(rem)

    assert emitted == ["Oh, you look tired.", "Eat some soup!"]


def test_chunker_splits_long_first_clause_on_comma() -> None:
    chunker = SpeechChunker(first_chunk_min_chars=20)
    out = chunker.push("Well now listen closely to me, because I have something to say")
    assert len(out) == 1
    assert out[0] == "Well now listen closely to me,"
    assert chunker.flush() == "because I have something to say"


def test_chunker_enforces_max_chars_without_punctuation() -> None:
    chunker = SpeechChunker(max_chars=30)
    out = chunker.push("one two three four five six seven eight nine ten")
    assert out
    assert all(len(c) <= 30 for c in out)
    rem = chunker.flush()
    assert rem
