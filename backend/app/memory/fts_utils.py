"""Shared FTS5 query-building helper.

FTS5's query syntax treats bare terms as restricted to simple word characters - a token
containing '.', '@', apostrophes, etc. (e.g. an email address) causes a syntax error if dropped
into a MATCH query unquoted. Wrapping every term as a quoted phrase sidesteps this entirely.
"""
from __future__ import annotations


def fts_quote(term: str) -> str:
    """Quote a term as an FTS5 phrase, escaping internal double-quotes per FTS5 syntax."""
    return '"' + term.replace('"', '""') + '"'
