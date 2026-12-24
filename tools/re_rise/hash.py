#!/usr/bin/env python3
"""RE Engine 的 murmur3 哈希（骨骼名 → u32），链节点/动作轨道用。

`hash_wide(name)` = 把名字转 UTF-16LE（每字符后一个 \\x00）再 murmur3（seed 0xFFFFFFFF）。
"""

from __future__ import annotations


def _fmix(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def murmur3(key: bytes, seed: int = 0xFFFFFFFF) -> int:
    c1 = 0xCC9E2D51
    c2 = 0x1B873593
    length = len(key)
    nblocks = length // 4
    h1 = seed
    for i in range(nblocks):
        b = i * 4
        k1 = key[b + 3] << 24 | key[b + 2] << 16 | key[b + 1] << 8 | key[b]
        k1 = (c1 * k1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (c2 * k1) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = nblocks * 4
    k1 = 0
    tail_size = length & 3
    if tail_size >= 3:
        k1 ^= key[tail + 2] << 16
    if tail_size >= 2:
        k1 ^= key[tail + 1] << 8
    if tail_size >= 1:
        k1 ^= key[tail]
    if tail_size > 0:
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (c2 * k1) & 0xFFFFFFFF
        h1 ^= k1
    return _fmix(h1 ^ length) & 0xFFFFFFFF


def hash_wide(name: str, seed: int = 0xFFFFFFFF) -> int:
    """RE 的宽字符（UTF-16LE）哈希：a → 61 00 b → 62 00 ..."""
    return murmur3(name.encode("utf-16-le"), seed)


def hash_narrow(name: str, seed: int = 0xFFFFFFFF) -> int:
    return murmur3(name.encode("utf-8"), seed)
