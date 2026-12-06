#!/usr/bin/env python
"""Role-namespaced random-number streams.

Every generator is seeded with crc32(f"{key}::{role}::{salt}"), where `key` identifies the subject,
`role` is one of ROLES (subsample, permute, chance, bootstrap) and `salt` is optional. Each role has
its own stream, so a permutation null does not share generator state with the count-equalized
subsampling of the statistic it tests. `::` is reserved as the delimiter (a key or salt containing
it raises ValueError), which makes the mapping from (key, role, salt) to seed string injective; an
unknown role also raises.
"""
from __future__ import annotations

import zlib

import numpy as np

ROLES = ("subsample", "permute", "chance", "bootstrap")

SEP = "::"


def _seed(key, role, salt=""):
    if role not in ROLES:
        raise ValueError(f"unknown RNG role {role!r}; expected one of {ROLES}")
    if SEP in key or SEP in salt:
        raise ValueError(f"{SEP!r} is reserved as the stream-key delimiter; got key={key!r} "
                         f"salt={salt!r}")
    return zlib.crc32(f"{key}{SEP}{role}{SEP}{salt}".encode())


def stream(key, role, salt=""):
    """One generator for one (subject, role, salt). Independent of every other role."""
    return np.random.default_rng(_seed(key, role, salt))


def streams(key, salt=""):
    """All four role streams for a subject, as a dict. The usual entry point."""
    return {r: stream(key, r, salt) for r in ROLES}
