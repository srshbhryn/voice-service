"""Per-language settings for analysis."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    whisper: str  # CrisperWhisper language code
    espeak: str  # espeak-ng voice for dictionary pronunciations
    fillers: frozenset[str]
    # Short words normally reduced in connected speech ("to" → tə), so a
    # difference there is not a mistake.
    function_words: frozenset[str]


LANGUAGES = {
    "en": Language(
        whisper="en",
        espeak="en-us",
        fillers=frozenset("um uh er erm hmm mm ah eh".split()),
        function_words=frozenset(
            "a an the to of and or but in on at for from with by as is are "
            "was were be been am i you he she it we they me him her us them "
            "my your his its our their this that these those there here do "
            "does did have has had will would can could should may might "
            "must not no so if then than just i'm it's that's don't i've "
            "we're you're they're".split(),
        ),
    ),
}
