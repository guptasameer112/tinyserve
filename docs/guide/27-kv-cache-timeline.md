# 27. Follow the scheduler and KV cache (G3)

[G3 notebook](../../notebooks/G3_kv_visualizer.ipynb) |
[Trace code](../../bench/kv_visualizer.py)

The pool has **four physical blocks, each with two token slots**. A prefills
`[1, 2, 3]` and decodes inputs `4` and `5`. B brings `[1, 2, 8]` during A's first
decode step. C arrives after both finish with an unrelated seven-token prompt.
The demo uses the real scheduler and allocator but simulates cache commits.
It does not compute key/value (KV) tensors.

## Read the timeline

In `[0,1] (3/4)`, `[0,1]` lists **physical block IDs in token order**, not token
IDs. `3/4` means **three committed positions out of four reserved slots**.
**Schedule** follows prefix claims and reservations. **Commit** updates lengths.
**Complete** releases finished requests. A dash means not yet arrived.

Each letter in a block column is one live reference. Both **cached** and
**empty** have zero references, but only cached blocks can still serve a prefix
hit. Empty does not mean zeroed. **Alloc. order** lists blocks a new reservation
can take: empty blocks first, then cached blocks from oldest to newest.

| Checkpoint | A | B | C | Block 0 | Block 1 | Block 2 | Block 3 | Alloc. order |
|---|---|---|---|---|---|---|---|---|
| Initial pool | - | - | - | empty | empty | empty | empty | `[0,1,2,3]` |
| A prefill: schedule | `[0,1]` (0/4) | - | - | A | A | empty | empty | `[2,3]` |
| A prefill: complete | `[0,1]` (3/4) | - | - | A | A | empty | empty | `[2,3]` |
| A+B: schedule | `[0,1]` (3/4) | `[0,2]` (2/4) | - | A+B | A | B | empty | `[3]` |
| A+B: commit | `[0,1]` (4/4) | `[0,2]` (3/4) | - | A+B | A | B | empty | `[3]` |
| A+B: complete | `[0,1]` (4/4) | finished | - | A | A | empty | empty | `[2,3]` |
| A grows: schedule | `[0,1,2]` (4/6) | finished | - | A | A | A | empty | `[3]` |
| A grows: complete | finished | finished | - | cached | cached | empty | empty | `[2,3,1,0]` |
| C prefill: schedule | finished | finished | `[2,3,1,0]` (0/8) | C | C | C | C | `[]` |
| C prefill: complete | finished | finished | finished | empty | cached | cached | cached | `[0,1,3,2]` |

## Why the blocks change hands

- **Reserve:** A owns blocks `0` and `1` at `0/4`. No new KV has been written.
- **Share:** A's fourth token fits in block `1`. B claims committed prefix
  `[1, 2]` in block `0` without copying and takes block `2` for its third token.
  Only block `3` is left to allocate.
- **Release:** B frees partial block `2`, but A still owns block `0`. A takes
  block `2` for its fifth token. When A finishes, its two full indexed blocks
  stay cached.
- **Evict:** C has no prefix hit. It takes empty blocks `2` and `3`, then
  reclaims cached blocks `1` and `0`. Their old index entries disappear
  before C would write any KV. The physical blocks now serve C.
