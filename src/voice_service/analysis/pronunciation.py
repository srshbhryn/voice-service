"""Pronunciation: the phones heard in each word vs. its dictionary phones."""

from collections import defaultdict
from dataclasses import dataclass

from . import dictionary
from .languages import Language
from .words import Word

# Multi-sound symbols the phoneme model can emit as one token; split them so
# both sides are spelled the same way.
SPLIT = {
    "əl": ["ə", "l"],
    "ɑːɹ": ["ɑː", "ɹ"],
    "ɔːɹ": ["ɔː", "ɹ"],
    "oːɹ": ["oː", "ɹ"],
    "ɛɹ": ["ɛ", "ɹ"],
    "ɪɹ": ["ɪ", "ɹ"],
    "ʊɹ": ["ʊ", "ɹ"],
    "aɪɚ": ["aɪ", "ɚ"],
    "aɪə": ["aɪ", "ə"],
}
# Pairs that are accent variation or recognizer noise, not errors
# (compared after dropping the length mark ː).
LOOSE = {
    frozenset(p)
    for p in [
        ("ɾ", "t"),
        ("ɾ", "d"),
        ("ə", "ɐ"),
        ("ə", "ᵻ"),
        ("ɪ", "ᵻ"),
        ("ə", "ʌ"),
        ("ɐ", "ʌ"),
        ("ɑ", "ɔ"),
        ("o", "oʊ"),
        ("e", "eɪ"),
        ("ɚ", "ɜ"),
    ]
}


@dataclass
class Issue:
    word: Word
    expected_ipa: str
    ops: list[str]


def split_phones(phones: list[str]) -> list[str]:
    return [part for p in phones for part in SPLIT.get(p, [p])]


def same(a: str, b: str) -> bool:
    a, b = a.replace("ː", ""), b.replace("ː", "")
    return a == b or frozenset((a, b)) in LOOSE


def diff(expected: list[str], heard: list[str]) -> list[str]:
    """Edit operations turning expected into heard.

    'θ→t' (substituted), '−d' (dropped), '+ə' (added).
    """
    n, m = len(expected), len(heard)
    cost = [
        [i + j if i == 0 or j == 0 else 0 for j in range(m + 1)]
        for i in range(n + 1)
    ]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
                cost[i - 1][j - 1]
                + (0 if same(expected[i - 1], heard[j - 1]) else 1),
            )
    ops, i, j = [], n, m
    while i or j:
        if (
            i
            and j
            and cost[i][j]
            == cost[i - 1][j - 1]
            + (0 if same(expected[i - 1], heard[j - 1]) else 1)
        ):
            if not same(expected[i - 1], heard[j - 1]):
                ops.append(f"{expected[i - 1]}→{heard[j - 1]}")
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(f"−{expected[i - 1]}")
            i -= 1
        else:
            ops.append(f"+{heard[j - 1]}")
            j -= 1
    return ops[::-1]


def find_issues(words: list[Word], language: Language) -> list[Issue]:
    """The words whose heard phones differ from the dictionary's."""
    candidates = [
        w
        for w in words
        if not w.is_event
        and not w.is_cutoff
        and w.key
        and w.key not in language.function_words
        and w.heard
    ]
    pronunciations = dictionary.lookup(
        sorted({w.key for w in candidates}),
        language.espeak,
    )
    issues = []
    for w in candidates:
        ipa, expected = pronunciations.get(w.key, ("", []))
        if not expected:
            continue
        ops = diff(split_phones(expected), split_phones(w.heard))
        if ops:
            issues.append(Issue(w, ipa, ops))
    return issues


def recurring(issues: list[Issue]) -> dict[str, list[str]]:
    """Sound differences seen in at least two words, most frequent first."""
    seen = defaultdict(list)
    for issue in issues:
        for op in dict.fromkeys(issue.ops):
            seen[op].append(issue.word.key)
    found = {
        op: list(dict.fromkeys(ws)) for op, ws in seen.items() if len(ws) >= 2
    }
    return dict(sorted(found.items(), key=lambda kv: -len(kv[1])))
