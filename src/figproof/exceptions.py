"""Domain exception hierarchy for figproof."""

from __future__ import annotations


class FigproofError(Exception):
    """Base exception for all figproof errors."""


class UnsupportedFormatError(FigproofError):
    """Raised when an input figure has an unsupported or unreadable format."""


class ProfileError(FigproofError):
    """Raised when a journal profile cannot be found or fails validation."""


class InspectionError(FigproofError):
    """Raised when extracting metadata or rendering a figure fails."""
