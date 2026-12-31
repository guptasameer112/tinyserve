"""F2a: Triton decode attention that reads paged K/V in place. Needs CUDA and Triton; import is safe without them."""
import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # shortcut: no kernel without Triton, install it in Colab before use
    triton = None

MAX_BLOCK_SIZE = 32  # the kernel holds a (group, block, head_dim) tile in registers; 64 risks spilling on a T4


def _power_of_two(value):
    return value > 0 and value & (value - 1) == 0


if triton is not None:
    @triton.jit
    def _paged_decode_kernel(
        out_ptr, query_ptr, key_ptr, value_ptr, value_scale_ptr, table_ptr, length_ptr, scale,
        stride_qr, stride_qh, stride_or, stride_oh,
        stride_kb, stride_ks, stride_kh, stride_tr,
        BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, GROUP: tl.constexpr, GROUP_PAD: tl.constexpr,
        INT8_VALUES: tl.constexpr,
    ):
        """One program = one request and one KV head, serving its GROUP query heads together."""
        row = tl.program_id(0)
        kv_head = tl.program_id(1)
        length = tl.load(length_ptr + row)
        group = tl.arange(0, GROUP_PAD)
        dim = tl.arange(0, HEAD_DIM)
        slot = tl.arange(0, BLOCK_SIZE)
        group_ok = group < GROUP
        query_head = kv_head * GROUP + group

        query = tl.load(
            query_ptr + row * stride_qr + query_head[:, None] * stride_qh + dim[None, :],
            mask=group_ok[:, None], other=0.0,
        ).to(tl.float32) * scale
        running_max = tl.full([GROUP_PAD], float("-inf"), tl.float32)
        running_sum = tl.zeros([GROUP_PAD], tl.float32)
        accumulator = tl.zeros([GROUP_PAD, HEAD_DIM], tl.float32)

        for block in range(0, (length + BLOCK_SIZE - 1) // BLOCK_SIZE):
            physical = tl.load(table_ptr + row * stride_tr + block).to(tl.int64)
            valid = block * BLOCK_SIZE + slot < length
            offsets = physical * stride_kb + slot[:, None] * stride_ks + kv_head * stride_kh + dim[None, :]
            # Masked loads never touch slots past the request's length or unowned blocks.
            keys = tl.load(key_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
            scores = tl.sum(query[:, None, :] * keys[None, :, :], axis=2)
            scores = tl.where(valid[None, :], scores, float("-inf"))
            new_max = tl.maximum(running_max, tl.max(scores, axis=1))
            weights = tl.exp(scores - new_max[:, None])
            rescale = tl.exp(running_max - new_max)
            values = tl.load(value_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
            if INT8_VALUES:
                # Packed FP32 scale per physical slot and KV head.
                scale_offset = (physical * BLOCK_SIZE + slot) * tl.num_programs(1) + kv_head
                value_scale = tl.load(value_scale_ptr + scale_offset, mask=valid, other=0.0)
                values = (values * value_scale[:, None]).to(tl.float16).to(tl.float32)
            accumulator = accumulator * rescale[:, None] + tl.sum(weights[:, :, None] * values[None, :, :], axis=1)
            running_sum = running_sum * rescale + tl.sum(weights, axis=1)
            running_max = new_max

        result = accumulator / running_sum[:, None]
        tl.store(
            out_ptr + row * stride_or + query_head[:, None] * stride_oh + dim[None, :],
            result.to(out_ptr.dtype.element_ty), mask=group_ok[:, None],
        )


def paged_decode_attention(query, key_pool, value_pool, block_tables, lengths, validate=True):
    """One query token per request attends to its whole paged prefix.

    query         (R, Hq, D) post-RoPE; D contiguous
    key_pool      (blocks, block_size, Hkv, D) for ONE layer; value_pool has the same shape
    block_tables  (R, M) int32 physical block per logical block; entries past a request's length are never read
    lengths       (R,) int32 visible positions per request, INCLUDING the new token; at least 1
    returns       (R, Hq, D) in the query dtype. Math runs in FP32 with an online softmax.

    validate=False skips the checks that need a GPU-to-CPU sync, for callers that built
    the metadata on the host and already know it is valid.
    """
    if triton is None:
        raise RuntimeError("Triton is not installed; the paged decode kernel needs it")
    if (query.ndim != 3 or key_pool.ndim != 4 or value_pool.shape != key_pool.shape
            or block_tables.ndim != 2 or lengths.ndim != 1):
        raise ValueError("expected query (R,Hq,D), pools (blocks,block_size,Hkv,D), tables (R,M), lengths (R,)")
    rows, query_heads, head_dim = query.shape
    blocks, block_size, kv_heads, pool_dim = key_pool.shape
    if rows == 0 or query_heads == 0 or head_dim != pool_dim or query_heads % kv_heads:
        raise ValueError("query must be nonempty and its heads must be a multiple of the KV heads")
    if not _power_of_two(head_dim) or not _power_of_two(block_size) or not 2 <= block_size <= MAX_BLOCK_SIZE:
        raise ValueError("head_dim and block_size must be powers of two, with 2 <= block_size <= %d" % MAX_BLOCK_SIZE)
    if not query.is_cuda or any(t.device != query.device for t in (key_pool, value_pool, block_tables, lengths)):
        raise ValueError("all tensors must be on one CUDA device")
    if (query.dtype not in (torch.float16, torch.float32) or key_pool.dtype != query.dtype
            or value_pool.dtype != query.dtype):
        raise ValueError("query and pools must share dtype float16 or float32")
    if block_tables.dtype != torch.int32 or lengths.dtype != torch.int32:
        raise ValueError("block_tables and lengths must be int32")
    if block_tables.shape[0] != rows or lengths.shape[0] != rows:
        raise ValueError("block_tables and lengths need one row per query")
    if query.stride(-1) != 1 or key_pool.stride(-1) != 1 or value_pool.stride() != key_pool.stride():
        raise ValueError("head_dim must be contiguous and both pools must share one layout")
    if validate:
        needed = (lengths.to(torch.int64) + block_size - 1) // block_size
        if int(lengths.min()) < 1 or int(needed.max()) > block_tables.shape[1]:
            raise ValueError("every length must be at least 1 and fit within its block table")
        used = block_tables[torch.arange(block_tables.shape[1], device=query.device)[None, :] < needed[:, None]]
        if used.numel() and (int(used.min()) < 0 or int(used.max()) >= blocks):
            raise ValueError("block table entries must be valid physical block IDs")

    output = torch.empty_like(query)
    _launch_paged_decode(output, query, key_pool, value_pool, block_tables, lengths)
    return output


def _launch_paged_decode(output, query, key_pool, value_pool, block_tables, lengths, value_scales=None):
    """Launch with prevalidated inputs; experimental codes share K strides and scales are packed."""
    rows, query_heads, head_dim = query.shape
    _, block_size, kv_heads, _ = key_pool.shape
    group = query_heads // kv_heads
    _paged_decode_kernel[(rows, kv_heads)](
        output, query, key_pool, value_pool, value_pool if value_scales is None else value_scales,
        block_tables, lengths, 1.0 / math.sqrt(head_dim),
        query.stride(0), query.stride(1), output.stride(0), output.stride(1),
        key_pool.stride(0), key_pool.stride(1), key_pool.stride(2), block_tables.stride(0),
        BLOCK_SIZE=block_size, HEAD_DIM=head_dim, GROUP=group, GROUP_PAD=max(2, 1 << (group - 1).bit_length()),
        INT8_VALUES=value_scales is not None,
    )
