"""Typed error taxonomy for news-auto pipeline stages.

Distinguishes transient/retryable errors from fatal configuration and contract errors.
Enforces Rule 3 of pipeline-architecture.md: explicit error handling.
"""

from __future__ import annotations

__all__ = [
    "ContractViolationError",
    "FatalConfigError",
    "PipelineError",
    "TransientRetryableError",
]


class PipelineError(Exception):
    """Base exception for all news-auto pipeline errors."""

    def __init__(
        self,
        message: str,
        stage: str | None = None,
        recoverable: bool = False,
        *args: object,
    ) -> None:
        super().__init__(message, *args)
        self.message = message
        self.stage = stage
        self.recoverable = recoverable

    def __str__(self) -> str:
        prefix = f"[{self.stage}] " if self.stage else ""
        return f"{prefix}{self.message}"


class TransientRetryableError(PipelineError):
    """Transient or retryable failures (e.g. network timeouts, HTTP 429/5xx, transient GPU/IO)."""

    def __init__(
        self,
        message: str,
        stage: str | None = None,
        recoverable: bool = True,
        *args: object,
    ) -> None:
        super().__init__(message, stage=stage, recoverable=recoverable, *args)


class ContractViolationError(PipelineError):
    """Contract, schema, invariant, or output validation failures."""

    def __init__(
        self,
        message: str,
        stage: str | None = None,
        recoverable: bool = False,
        *args: object,
    ) -> None:
        super().__init__(message, stage=stage, recoverable=recoverable, *args)


class FatalConfigError(PipelineError):
    """Fatal configuration, missing file/path, or authentication failures."""

    def __init__(
        self,
        message: str,
        stage: str | None = None,
        recoverable: bool = False,
        *args: object,
    ) -> None:
        super().__init__(message, stage=stage, recoverable=recoverable, *args)
