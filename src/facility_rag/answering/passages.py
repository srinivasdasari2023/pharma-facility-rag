"""Turn passage text into plain statements that can be quoted on their own."""

import re


def statements(text: str) -> list[str]:
    """Split prose into sentences and each table row into one labelled statement."""
    result: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.strip().splitlines()
        if len(lines) > 2 and all(line.startswith("|") for line in lines):
            header, _, *rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
            for row in rows:
                values = "; ".join(
                    f"{name} {value}" for name, value in zip(header[1:], row[1:], strict=True)
                )
                result.append(f"{row[0]}: {values}.")
        else:
            prose = " ".join(line.strip() for line in lines)
            result += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", prose) if s]
    return result
