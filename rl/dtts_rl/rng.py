from __future__ import annotations

_MASK32 = 0xFFFFFFFF
_TWO_POW_32 = float(2**32)


class SeededRng:
    __slots__ = ("state",)

    def __init__(self, seed: int = 1) -> None:
        self.state = int(seed) & _MASK32

    def __call__(self) -> float:
        self.state = (self.state * 1664525 + 1013904223) & _MASK32
        return self.state / _TWO_POW_32
