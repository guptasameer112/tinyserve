"""F1b: a block allocator whose released, indexed blocks stay cached until space is needed."""
from collections import OrderedDict
from numbers import Integral

from tinyserve.engine.block_manager import BlockAllocator, BlockPoolExhausted, _positive_integer


class PrefixBlockAllocator(BlockAllocator):
    """Adds a CACHED state: reference count 0, still indexed, K/V kept for reuse.

    free + cached + live = pool. num_free_blocks counts what an allocation can obtain
    (free + cached), so scheduler capacity checks stay valid. Live blocks are never reclaimed.
    """
    def __init__(self, num_blocks, index):
        super().__init__(num_blocks)
        self.index = index
        self._cached = OrderedDict()  # ref-0 indexed blocks; the first one is evicted first

    @property
    def cached_blocks(self):
        return tuple(self._cached)

    @property
    def num_cached_blocks(self):
        return len(self._cached)

    @property
    def free_blocks(self):
        """Snapshot in next-allocation order: empty blocks, then cached blocks oldest first."""
        return super().free_blocks + tuple(self._cached)

    @property
    def num_free_blocks(self):
        return len(self._free) + len(self._cached)

    def allocate(self, count):
        """Take empty blocks first, then evict the oldest cached ones. All or nothing."""
        count = _positive_integer("count", count)
        if count > self.num_free_blocks:
            raise BlockPoolExhausted(
                "need %d blocks but only %d are free or cached" % (count, self.num_free_blocks)
            )
        blocks = []
        for _ in range(count):
            if self._free:
                block = self._free.pop()
            else:
                block, _unused = self._cached.popitem(last=False)
                self.index.forget(block)  # its K/V is about to be overwritten
            self._ref_counts[block] = 1
            blocks.append(block)
        return tuple(blocks)

    def retain(self, block):
        """Claim a block; a cached block becomes live again without recomputation."""
        if isinstance(block, Integral) and not isinstance(block, bool) and block in self._cached:
            del self._cached[block]
            self._ref_counts[block] = 1
        else:
            super().retain(block)

    def release(self, block):
        block = self._live_block(block)
        self._ref_counts[block] -= 1
        if self._ref_counts[block] == 0:
            if self.index.contains_block(block):
                self._cached[block] = None  # newest: evicted last
            else:
                self._free.append(block)

    def release_many(self, blocks):
        """Release a request's table tail-first, so a chain's end is evicted before its start."""
        for block in reversed(tuple(blocks)):
            self.release(block)
