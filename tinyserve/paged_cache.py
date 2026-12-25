"""D2/D3: disjoint block tables, managed ownership and PyTorch gather attention."""
from numbers import Integral
from types import MappingProxyType

import torch

from tinyserve.models.gqa import grouped_query_attention
from tinyserve.engine.block_manager import BlockAllocator, _positive_integer
from tinyserve.engine.prefix_allocator import PrefixBlockAllocator
from tinyserve.engine.prefix_index import PrefixIndex
from tinyserve.weights import head_dim


class _ForwardPlan:
    """Per-forward index tensors shared by every layer. Valid only for these exact tensors."""
    __slots__ = ("positions", "sequence_ids", "groups", "slots", "prefix_slots", "visible")

    def __init__(self, positions, sequence_ids, groups, slots, prefix_slots, visible):
        self.positions, self.sequence_ids, self.groups = positions, sequence_ids, groups
        self.slots, self.prefix_slots, self.visible = slots, prefix_slots, visible


class PagedKVCache:
    """Shared K/V pool (layers, physical_blocks, block_size, KV_heads, head_dim).

    Block tables are immutable and disjoint for D2; no allocator or sharing.
    Each request has its own committed length. Writes affect only append slots;
    all active lengths advance together after a successful complete model forward.
    """
    def __init__(self, model, num_blocks, block_size, block_tables):
        self.num_blocks = _positive_integer("num_blocks", num_blocks)
        self.block_size = _positive_integer("block_size", block_size)
        if not isinstance(block_tables, dict) or not block_tables:
            raise ValueError("block_tables must be a nonempty request-ID to block-list dictionary")
        tables = {}
        used = set()
        for request_id, blocks in block_tables.items():
            if isinstance(request_id, bool) or not isinstance(request_id, Integral) or request_id < 0:
                raise ValueError("request IDs must be nonnegative integers")
            if not isinstance(blocks, (list, tuple)) or not blocks:
                raise ValueError("each block table must be a nonempty list/tuple")
            for block in blocks:
                if (isinstance(block, bool) or not isinstance(block, Integral)
                        or not 0 <= block < self.num_blocks):
                    raise ValueError("physical block ID is out of range")
                if block in used:
                    raise ValueError("D2 block tables must be disjoint, without repeated blocks")
                used.add(block)
            tables[int(request_id)] = tuple(int(block) for block in blocks)
        self._initialize_storage(model, tables)

    def _initialize_storage(self, model, tables):
        self.model = model
        self._tables = tables
        self.block_tables = MappingProxyType(self._tables)
        self._lengths = {request_id: 0 for request_id in tables}
        weight = model.get_input_embeddings().weight
        config = model.config
        shape = (config.num_hidden_layers, self.num_blocks, self.block_size,
                 config.num_key_value_heads, head_dim(config))
        self.key = weight.new_empty(shape)
        self.value = weight.new_empty(shape)
        self.hoist_validation = False
        self._plan = None

    @property
    def lengths(self):
        return MappingProxyType(self._lengths)

    @property
    def allocated_bytes(self):
        return 2 * self.key.numel() * self.key.element_size()

    def reset(self, request_id):
        if (isinstance(request_id, bool) or not isinstance(request_id, Integral)
                or request_id not in self.block_tables):
            raise ValueError("unknown request ID")
        self._plan = None
        self._lengths[request_id] = 0

    def _validate_layout(self, positions, sequence_ids):
        if (not isinstance(positions, torch.Tensor) or positions.ndim != 1 or positions.numel() == 0
                or positions.dtype not in (torch.int32, torch.int64)):
            raise ValueError("paged positions must be a nonempty integer (tokens,) tensor")
        if (not isinstance(sequence_ids, torch.Tensor) or sequence_ids.shape != positions.shape
                or sequence_ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("paged sequence_ids must be an integer tensor matching positions")
        if positions.device != self.key.device or sequence_ids.device != positions.device:
            raise ValueError("paged positions/sequence_ids must be on the cache device")
        if bool((positions < 0).any()):
            raise ValueError("paged positions must be nonnegative")
        groups = {}
        for request_id in sequence_ids.unique().tolist():
            if request_id not in self.block_tables:
                raise ValueError("unknown request ID")
            indices = (sequence_ids == request_id).nonzero().flatten()
            if bool((positions[indices] >= len(self.block_tables[request_id]) * self.block_size).any()):
                raise ValueError("request block-table capacity exceeded")
            groups[request_id] = indices
        return groups

    def _request_slots(self, request_id, positions):
        table = positions.new_tensor(self.block_tables[request_id])
        physical_blocks = table[torch.div(positions, self.block_size, rounding_mode="floor").long()]
        return physical_blocks * self.block_size + positions.remainder(self.block_size)

    def slot_mapping(self, positions, sequence_ids):
        """Physical slot = table[position // block_size] * block_size + position % block_size."""
        groups = self._validate_layout(positions, sequence_ids)
        slots = torch.empty_like(positions)
        for request_id, indices in groups.items():
            slots[indices] = self._request_slots(request_id, positions[indices])
        return slots

    def validate_request(self, model, positions, sequence_ids):
        if model is not self.model:
            raise ValueError("paged cache belongs to a different model")
        weight = model.get_input_embeddings().weight
        if self.key.device != weight.device or self.key.dtype != weight.dtype:
            raise ValueError("paged cache device/dtype must match the model; recreate after moving or casting")
        if model.training or torch.is_grad_enabled():
            raise ValueError("paged forward requires eval mode and disabled gradients")
        groups = self._validate_layout(positions, sequence_ids)
        for request_id, indices in groups.items():
            start = self._lengths[request_id]
            end = start + indices.numel()
            if end > model.config.max_position_embeddings:
                raise ValueError("request exceeds the model context limit")
            expected = torch.arange(start, end, device=positions.device, dtype=positions.dtype)
            if not torch.equal(positions[indices], expected):
                raise ValueError("paged positions must append consecutively from each request length")
        return groups

    def prepare_forward(self, model, positions, sequence_ids):
        """Validate one forward. With hoist_validation, also build what every layer reuses.

        Validation is the same as validate_request. The extra work is the append slots, each
        request's gather indices and its visibility mask: they depend on positions, tables and
        committed lengths, which cannot change until commit, so they are built once per forward
        instead of once per layer. Layers then reach no GPU-to-CPU sync.
        """
        self._plan = None
        groups = self.validate_request(model, positions, sequence_ids)
        if not self.hoist_validation:
            return groups
        slots = torch.empty_like(positions)
        prefix_slots, visible = {}, {}
        for request_id, indices in groups.items():
            request_positions = positions[indices]
            slots[indices] = self._request_slots(request_id, request_positions)
            key_positions = torch.arange(self._lengths[request_id] + indices.numel(),
                                         device=positions.device, dtype=positions.dtype)
            prefix_slots[request_id] = self._request_slots(request_id, key_positions).long()
            visible[request_id] = key_positions[None, :] <= request_positions[:, None]
        self._plan = _ForwardPlan(positions, sequence_ids, groups, slots.long(), prefix_slots, visible)
        return groups

    def attend(self, layer_index, query, key, value, positions, sequence_ids):
        """Append post-RoPE K/V, gather each logical prefix, and scatter request outputs."""
        plan = self._plan
        hoisted = plan is not None and plan.positions is positions and plan.sequence_ids is sequence_ids
        groups = plan.groups if hoisted else self.validate_request(self.model, positions, sequence_ids)
        if (isinstance(layer_index, bool) or not isinstance(layer_index, Integral)
                or not 0 <= layer_index < self.key.shape[0]):
            raise ValueError("paged layer index is out of range")
        expected_shape = (positions.numel(),) + tuple(self.key.shape[-2:])
        if key.shape != expected_shape or value.shape != expected_shape:
            raise ValueError("paged K/V must have shape (new_tokens, KV_heads, head_dim)")
        if (key.device != self.key.device or value.device != self.key.device
                or key.dtype != self.key.dtype or value.dtype != self.key.dtype):
            raise ValueError("paged K/V device/dtype must match storage")
        if (query.ndim != 3 or query.shape[0] != positions.numel()
                or query.shape[-1] != self.key.shape[-1] or query.shape[1] <= 0
                or query.shape[1] % self.key.shape[-2] != 0
                or query.device != key.device or query.dtype != key.dtype):
            raise ValueError("paged query must match token count, GQA heads, head_dim, device and dtype")
        slots = plan.slots if hoisted else self.slot_mapping(positions, sequence_ids).long()
        layer_key = self.key[layer_index].reshape(-1, *self.key.shape[-2:])
        layer_value = self.value[layer_index].reshape_as(layer_key)
        layer_key.index_copy_(0, slots, key)
        layer_value.index_copy_(0, slots, value)
        output = torch.empty_like(query)
        for request_id, indices in groups.items():
            if hoisted:
                prefix_slots, visible = plan.prefix_slots[request_id], plan.visible[request_id]
            else:
                end = self._lengths[request_id] + indices.numel()
                key_positions = torch.arange(end, device=positions.device, dtype=positions.dtype)
                prefix_slots = self._request_slots(request_id, key_positions).long()
                visible = key_positions[None, :] <= positions[indices, None]
            request_output, _ = grouped_query_attention(
                query[indices], layer_key[prefix_slots], layer_value[prefix_slots], visible,
                check_visible=not hoisted,  # a request's own position is always visible by construction
            )
            output[indices] = request_output
        return output

    def commit(self, sequence_ids):
        """Called by the model only after all layers and logits have succeeded."""
        self._plan = None
        for request_id in sequence_ids.unique().tolist():
            self._lengths[request_id] += int((sequence_ids == request_id).sum().item())


class ManagedPagedKVCache(PagedKVCache):
    """D3: grow and release disjoint request tables over one fixed D2 pool.

    Reserve capacity explicitly before forwarding. Reservations do not commit
    tokens; a failed forward keeps its reservation for retry.

    F1b (opt-in prefix_caching=True): finished full blocks stay cached and indexed so a
    new request can claim them with admit_with_prefix. Shared blocks are full and never
    written. num_free_blocks then counts free plus cached blocks.

    F2c (opt-in hoist_validation=True): prepare_forward builds each forward's index
    tensors once, so layers skip repeated validation. Outputs are unchanged.
    """
    def __init__(self, model, num_blocks, block_size, prefix_caching=False, hoist_validation=False):
        block_size = _positive_integer("block_size", block_size)
        if not isinstance(hoist_validation, bool):
            raise ValueError("hoist_validation must be a bool")
        if prefix_caching:
            weight, config = model.get_input_embeddings().weight, model.config
            salt = repr((str(weight.dtype), config.num_hidden_layers,
                         config.num_key_value_heads, head_dim(config))).encode()
            self._allocator = PrefixBlockAllocator(num_blocks, PrefixIndex(block_size, salt))
        else:
            self._allocator = BlockAllocator(num_blocks)
        self.num_blocks = self._allocator.num_blocks
        self.block_size = block_size
        self._initialize_storage(model, {})
        self.hoist_validation = hoist_validation

    @property
    def prefix_caching(self):
        return isinstance(self._allocator, PrefixBlockAllocator)

    @property
    def prefix_index(self):
        self._require_prefix_caching()
        return self._allocator.index

    @property
    def cached_blocks(self):
        self._require_prefix_caching()
        return self._allocator.cached_blocks

    @property
    def num_cached_blocks(self):
        self._require_prefix_caching()
        return self._allocator.num_cached_blocks

    def _require_prefix_caching(self):
        if not self.prefix_caching:
            raise ValueError("prefix caching is disabled for this cache")

    def _known_request(self, request_id):
        if (isinstance(request_id, bool) or not isinstance(request_id, Integral)
                or request_id not in self._tables):
            raise ValueError("unknown request ID")
        return int(request_id)

    @property
    def free_blocks(self):
        return self._allocator.free_blocks

    @property
    def ref_counts(self):
        return self._allocator.ref_counts

    @property
    def num_free_blocks(self):
        return self._allocator.num_free_blocks

    def reserve(self, request_id, total_tokens):
        """Admit/grow one request to a total processed-token capacity, atomically."""
        if (isinstance(request_id, bool) or not isinstance(request_id, Integral)
                or request_id < 0):
            raise ValueError("request IDs must be nonnegative integers")
        request_id = int(request_id)
        total_tokens = _positive_integer("total_tokens", total_tokens)
        if total_tokens > self.model.config.max_position_embeddings:
            raise ValueError("request exceeds the model context limit")
        if total_tokens < self._lengths.get(request_id, 0):
            raise ValueError("reservation cannot be shorter than the committed prefix")
        current = self._tables.get(request_id, ())
        required = (total_tokens + self.block_size - 1) // self.block_size
        extra = required - len(current)
        added = self._allocator.allocate(extra) if extra > 0 else ()
        self._plan = None
        self._tables[request_id] = current + added
        self._lengths.setdefault(request_id, 0)
        return self._tables[request_id]

    def admit_with_prefix(self, request_id, token_ids):
        """Admit a new request on cached blocks that already hold its prefix K/V.

        Returns the number of reused tokens, which is also the committed length.
        The final token is never reused. Call reserve() next to grow the table.
        """
        self._require_prefix_caching()
        if (isinstance(request_id, bool) or not isinstance(request_id, Integral)
                or request_id < 0):
            raise ValueError("request IDs must be nonnegative integers")
        request_id = int(request_id)
        if request_id in self._tables:
            raise ValueError("request has already been admitted")
        blocks = self._allocator.index.match(token_ids)
        for block in blocks:  # claim before any allocation so none can be evicted
            self._allocator.retain(block)
        self._plan = None
        self._tables[request_id] = blocks
        self._lengths[request_id] = len(blocks) * self.block_size
        return self._lengths[request_id]

    def register_prefix(self, request_id, token_ids):
        """Index this request's full committed blocks; call after a successful forward commit.

        Returns the number of newly indexed blocks. Blocks past the committed length
        are never indexed, since they may still be written.
        """
        self._require_prefix_caching()
        request_id = self._known_request(request_id)
        committed = self._lengths[request_id]
        if not isinstance(token_ids, (list, tuple)) or len(token_ids) < committed:
            raise ValueError("token_ids must be a list covering the committed prefix")
        return self._allocator.index.register(list(token_ids[:committed]), self._tables[request_id])

    def reset(self, request_id):
        if self.prefix_caching:
            raise ValueError("reset would overwrite indexed or shared blocks; release the request instead")
        super().reset(request_id)

    def release_request(self, request_id):
        """Forget a request and return its blocks, without clearing tensor bytes."""
        if (isinstance(request_id, bool) or not isinstance(request_id, Integral)
                or request_id not in self._tables):
            raise ValueError("unknown request ID")
        self._plan = None
        self._allocator.release_many(self._tables.pop(request_id))
        del self._lengths[request_id]
