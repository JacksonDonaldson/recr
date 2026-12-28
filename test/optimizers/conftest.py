"""Helpers for testing call placement independently of tail selection."""

from __future__ import annotations

import pytest

from isa.isa import ISA


@pytest.fixture
def call_outlining(monkeypatch):
    """Keep a more profitable tail from masking call-specific safety checks."""
    monkeypatch.setattr(ISA, "outline_tail", lambda self, block: None)
