"""A word of the verbatim transcript."""

import re
from dataclasses import dataclass, field


@dataclass
class Word:
    text: str
    start: float
    end: float
    heard: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return re.sub(r"[^\w'-]", "", self.text).lower()

    @property
    def is_event(self) -> bool:  # [um], [uh], [laughter], ...
        return self.text.lstrip().startswith("[")

    @property
    def is_cutoff(self) -> bool:  # false start like "th-"
        return self.key.endswith("-")
