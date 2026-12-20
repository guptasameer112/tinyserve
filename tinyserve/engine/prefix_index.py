"""F1a: hash-chained index of full KV blocks. Pure Python; no tensors or allocator."""
import hashlib
import struct
from numbers import Integral

from tinyserve.engine.block_manager import _positive_integer


def _tokens(name, token_ids):
    if not isinstance(token_ids, (list, tuple)):
        raise ValueError("%s must be a list or tuple of nonnegative integers" % name)
    for token in token_ids:
        if isinstance(token, bool) or not isinstance(token, Integral) or token < 0:
            raise ValueError("%s must contain only nonnegative integers" % name)
    return tuple(int(token) for token in token_ids)


class PrefixIndex:
    """Map each full token block's chain hash to the physical block holding its K/V.

    K/V at a position depends on every earlier token, so a block's hash covers its
    parent block's hash too. A hit therefore proves the whole prefix matches.
    Reference counts and eviction belong to the allocator (F1b); this class only
    forgets a block when asked.
    """
    def __init__(self, block_size, salt=b""):
        self.block_size = _positive_integer("block_size", block_size)
        if not isinstance(salt, bytes):
            raise ValueError("salt must be bytes naming the model/dtype the K/V came from")
        self._root = hashlib.sha256(
            b"tinyserve-prefix-v1" + salt + struct.pack("<q", self.block_size)
        ).digest()
        self._entries = {}   # chain digest -> (physical block, block tokens)
        self._by_block = {}  # physical block -> chain digest

    def __len__(self):
        return len(self._entries)

    def _digest(self, parent, block_tokens):
        return hashlib.sha256(
            parent + struct.pack("<%dq" % len(block_tokens), *block_tokens)
        ).digest()

    def _chain(self, tokens, max_blocks):
        parent = self._root
        for index in range(max_blocks):
            block_tokens = tokens[index * self.block_size:(index + 1) * self.block_size]
            parent = self._digest(parent, block_tokens)
            yield parent, block_tokens

    def block_hashes(self, token_ids):
        """Chain digests of the full blocks in token_ids; a trailing partial block has none."""
        tokens = _tokens("token_ids", token_ids)
        return tuple(digest for digest, _ in self._chain(tokens, len(tokens) // self.block_size))

    def match(self, token_ids):
        """Physical blocks for the longest cached prefix, in logical order. Never mutates.

        The final token is never shared: its row must still run to produce logits.
        """
        tokens = _tokens("token_ids", token_ids)
        blocks = []
        for digest, block_tokens in self._chain(tokens, max(len(tokens) - 1, 0) // self.block_size):
            entry = self._entries.get(digest)
            # Comparing tokens makes a hash collision a miss, not wrong K/V.
            if entry is None or entry[1] != block_tokens:
                break
            blocks.append(entry[0])
        return tuple(blocks)

    def register(self, token_ids, blocks):
        """Index the full blocks of committed tokens; blocks[i] holds token block i.

        The first block registered for a prefix wins; a later duplicate stays unindexed.
        Returns the number of newly indexed blocks. Raises, changing nothing, if a
        physical block is still indexed for different content.
        """
        tokens = _tokens("token_ids", token_ids)
        if not isinstance(blocks, (list, tuple)) or any(
                isinstance(block, bool) or not isinstance(block, Integral) or block < 0
                for block in blocks) or len(set(blocks)) != len(blocks):
            raise ValueError("blocks must be distinct nonnegative physical block IDs")
        planned = []
        count = min(len(blocks), len(tokens) // self.block_size)
        for index, (digest, block_tokens) in enumerate(self._chain(tokens, count)):
            entry = self._entries.get(digest)
            if entry is not None:
                if entry[1] != block_tokens:
                    break  # hash collision: stop, so entries never rest on unverified parents
                continue
            block = int(blocks[index])
            if self._by_block.get(block, digest) != digest:
                raise ValueError("physical block is still indexed for different content")
            planned.append((digest, block, block_tokens))
        for digest, block, block_tokens in planned:
            self._entries[digest] = (block, block_tokens)
            self._by_block[block] = digest
        return len(planned)

    def contains_block(self, block):
        return block in self._by_block

    def forget(self, block):
        """Drop a block's entry, e.g. on eviction. Later blocks of its chain become unreachable."""
        digest = self._by_block.pop(block, None)
        if digest is None:
            return False
        del self._entries[digest]
        return True
