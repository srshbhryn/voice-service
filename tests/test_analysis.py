import numpy as np
import pytest

from voice_service import analysis
from voice_service.analysis import (
    Analysis,
    Issue,
    Word,
    fluency,
    pronunciation,
)
from voice_service.models import ModelStore


def test_diff_substitution_drop_and_add():
    assert pronunciation.diff(["θ", "ɪ", "ŋ", "k"], ["t", "ɪ", "ŋ", "k"]) == [
        "θ→t",
    ]
    assert pronunciation.diff(["h", "æ", "n", "d"], ["h", "æ", "n"]) == ["−d"]
    assert pronunciation.diff(
        ["s", "t", "ʌ", "d", "i"],
        ["ə", "s", "t", "ʌ", "d", "i"],
    ) == ["+ə"]


def test_diff_ignores_loose_pairs_and_length():
    assert (
        pronunciation.diff(["w", "ɔː", "ɾ", "ɚ"], ["w", "ɑ", "t", "ɜː"]) == []
    )


def test_split_phones():
    assert pronunciation.split_phones(["k", "ɑːɹ"]) == ["k", "ɑː", "ɹ"]


def make_analysis(words: list[Word]) -> Analysis:
    return Analysis(5.0, "test", "en", words, "", "", None)


def test_fluency():
    words = [
        Word("I", 0.0, 0.2),
        Word("[um]", 0.3, 0.5),
        Word("the", 0.6, 0.7),
        Word("the", 0.8, 0.9),
        Word("th-", 1.0, 1.1),
        Word("thing", 2.1, 2.5),
    ]
    stats = fluency.measure(make_analysis(words), pause_min=0.5)
    assert stats.word_count == 5
    assert stats.fillers == {"um": 1}
    assert stats.repeats == 1
    assert stats.false_starts == 1
    assert [
        (p.start_seconds, p.seconds, p.before_word) for p in stats.pauses
    ] == [
        (1.1, 1.0, "thing"),
    ]
    assert stats.words_per_minute == round(5 / 2.5 * 60)


def test_fluency_of_silence():
    stats = fluency.measure(make_analysis([]), pause_min=0.5)
    assert (stats.word_count, stats.words_per_minute, stats.pauses) == (
        0,
        0,
        [],
    )


def test_recurring_needs_two_words():
    think, three, very = (
        Word("think", 0, 1),
        Word("three", 1, 2),
        Word("very", 2, 3),
    )
    issues = [
        Issue(think, "", ["θ→t"]),
        Issue(three, "", ["θ→t", "−ɹ"]),
        Issue(very, "", ["v→w"]),
    ]
    assert pronunciation.recurring(issues) == {"θ→t": ["think", "three"]}


def test_analyzer_rejects_bad_input(tmp_path):
    store = ModelStore(tmp_path)
    with pytest.raises(ValueError, match="model size"):
        analysis.Analyzer(store, "huge")
    analyzer = analysis.Analyzer(store)
    with pytest.raises(ValueError, match="language"):
        analyzer.analyze(np.zeros(16000, np.float32), language="xx")
    with pytest.raises(ValueError, match="shorter"):
        analyzer.analyze(np.zeros(100, np.float32))
