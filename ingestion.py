"""Index local UTF-8 contracts without moving the first sentence into a heading."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"
HEADING = re.compile(r"^(\d+)\.\s+([^\n]+)$")


@dataclass(frozen=True)
class Clause:
    source: str
    section: str
    title: str
    start: int
    end: int
    text: str

    @property
    def citation(self):
        return f"{self.source} §{self.section} L{self.start}–{self.end}"


def split(path, strategy="clause", size=900):
    if strategy not in ("clause", "paragraph") or size < 1:
        raise ValueError("Choose clause or paragraph and a positive size")
    lines = path.read_text(encoding="utf8").splitlines()
    boundaries = [
        (i, *m.groups())
        for i, s in enumerate(lines)
        if (m := HEADING.fullmatch(s.strip()))
    ]
    if not boundaries:
        boundaries = [(-1, "0", path.stem)]
    elif boundaries[0][0]:
        boundaries.insert(0, (-1, "0", "Parties and dates"))
    for j, (h, num, title) in enumerate(boundaries):
        stop = boundaries[j + 1][0] if j + 1 < len(boundaries) else len(lines)
        begin = None
        for i in range(h + 1, stop + 1):
            s = lines[i].strip() if i < stop else ""
            border = s == "SIGNATURES" or i == stop or bool(re.fullmatch(r"-{3,}", s))
            if begin is not None and (
                border
                or (not s and strategy == "paragraph")
                or len("\n".join(lines[begin : i + 1])) > size
            ):
                end = i
                while end > begin and not lines[end - 1].strip():
                    end -= 1
                yield Clause(
                    path.name, num, title, begin + 1, end, "\n".join(lines[begin:end])
                )
                begin = None
            if s == "SIGNATURES":
                break
            if s and not border and begin is None:
                begin = i


def index(directory=DATA, strategy="clause"):
    return [
        c for path in sorted(directory.glob("*.txt")) for c in split(path, strategy)
    ]


if __name__ == "__main__":
    for clause in index():
        print(json.dumps(asdict(clause), ensure_ascii=False))
