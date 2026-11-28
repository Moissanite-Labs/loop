"""Fail-closed typed exceptions for sililoop."""

from __future__ import annotations


class SililoopError(ValueError):
    """Base error for all sililoop invariants and numerical guards."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


class LoopTopologyError(SililoopError):
    """Raised when recurrent loop topology violates 0 B KV reuse or bounds."""


class ContractionError(SililoopError):
    """Raised when spectral contraction rho >= phi^-1 or step divergence triggers."""


class SubspaceLeakError(SililoopError):
    """Raised when Double-GS QR projection leaks beyond tolerance."""


class KirchhoffConservationError(SililoopError):
    """Raised when MoE cache slot conservation or VRAM disjointness fails."""


class CacheContractError(SililoopError):
    """Raised on invalid cache parameters, dimensions, or lookahead inputs."""
