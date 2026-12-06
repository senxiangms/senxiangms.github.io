---
layout: page
title: "Varlen Flash Attention using a Tile API"
---

*Outline only — section skeleton, prose to be filled in.*

[A Tile-level API for NPU kernels](tile_api) described the vocabulary: a tile
whose layout and location are part of its type, `TLOAD` / `TSTORE` /
`TMATMUL` / `VecKernel`, and `AsyncTask` handles instead of barriers. This
article is the other half — one real kernel written in that vocabulary,
variable-length paged Flash Attention, from the entry signature down to the
eleven-step chain that runs per KV block.

It is the kernel worth writing up, because it uses every part of the API at
once: ragged shapes handled three different ways — a valid shape smaller than
the capacity shape, a generated mask, and a bounded write-back — two matmul
operand layouts, gather from a page table, an online softmax whose state is
carried across blocks in L2, and a software pipeline that overlaps four
engines while the scalar core waits exactly once per batch.

# 1. What varlen paged Flash Attention is

The name has three parts, and each one is a separate problem. *Attention* is
the computation. *Flash* is how it is arranged so that the intermediate never
has to exist. *Varlen* and *paged* are what serving a real batch of requests
does to the shapes and the addressing.

## Attention, and the matrix that does not fit

For one head, with `Q`, `K`, `V` of shape `[n, d]`:

```text
S = Q K^T / sqrt(d)        [n, n]
P = softmax(S, axis=-1)    [n, n]
O = P V                    [n, d]
```

The output is `[n, d]` — for a 2048-token prompt with `head_dim` 128, that is
1 MiB in fp32. The intermediate `S` is `[n, n]`: 4.2 million entries, 16 MiB.
A core on this chip has 256 KiB of L2 and 16 KiB of vector L1. `S` is
not merely inconvenient to keep, it is two orders of magnitude too large, and
it grows quadratically while the output grows linearly.

It is also not wanted. Nothing downstream reads `S` or `P`; they exist only
because `softmax` was written as a function of a whole row.

## Flash Attention: never form the row

Flash Attention computes the same `O` without ever holding a full row of `P`.
Walk `K` and `V` in blocks of `B` tokens. For a block of query rows, keep
three things: the running row max `m`, the running row sum `l`, and the output
accumulator `O`. For KV block `j`:

```text
S_j     = Q K_j^T / sqrt(d)                 [rows, B]
m_new   = max(m, rowmax(S_j))
alpha   = exp(m - m_new)                    rescale factor, per row
P_j     = exp(S_j - m_new)                  [rows, B]
l       = alpha * l + rowsum(P_j)
O       = alpha * O + P_j V_j
m       = m_new
```

and divide once at the end: `O / l`. The `alpha` factor is what makes this
exact rather than approximate. Each time a larger maximum appears, everything
accumulated so far was exponentiated against a smaller one, and multiplying by
`exp(m_old - m_new)` corrects it — algebraically, not statistically. The
result is the same softmax, reassociated.

What this buys is a working set of `O(rows x B)` that does not depend on `n`.
`S_j` for a 16-row by 128-token block is 8 KiB in fp32; it fits, it is reused
immediately, and it is thrown away. The cost is that the KV loop is now
sequential in a specific way — `m`, `l` and `O` carry across blocks, and that
dependency is the backbone of the pipeline in part 4.

## Varlen: the batch is packed, not padded

A serving batch is a set of independent requests with unrelated lengths: a
70-token prompt, a 3-token prompt, a single decode step against 300 tokens of
history. The obvious layout is `[batch, max_seqlen, heads, d]`, padded. For
that example the padding is most of the tensor, and because attention is
quadratic, the wasted compute is worse than the wasted memory.

The varlen layout drops the batch dimension entirely. All Q tokens of all
requests are concatenated along one axis, and the per-request lengths are
passed separately as metadata:

```text
padded                            packed (varlen)
┌──────────────────────────┐      ┌────────────┬──┬─┐
│ req 0 ███████░░░░░░░░░░░ │      │ req 0      │r1│2│   q_lens = [70, 3, 1]
│ req 1 ███░░░░░░░░░░░░░░░ │      └────────────┴──┴─┘
│ req 2 █░░░░░░░░░░░░░░░░░ │        74 tokens, no holes
└──────────────────────────┘
  3 x 70 tokens, 70% padding
```

Nothing is wasted, and nothing lines up any more. A request no longer starts
at a known offset — it starts wherever the previous one ended. Tile boundaries
and request boundaries are unrelated, so a block of query rows can straddle
two requests, and the last block of anything is some arbitrary size. That is
the raggedness this kernel spends most of its complexity on.

## Paged: K and V are a list of page numbers

The second layout decision comes from the KV cache rather than from this
kernel. A live request's KV grows by one token per decode step, and its final
length is not known when it starts. Allocating a contiguous buffer per request
means reserving the maximum length for every one of them.

So the cache is paged: fixed 16-token pages drawn from a shared pool, and a
request's KV is described by a *page table*, a list of absolute page numbers
in the order the tokens appear. K and V get separate tables.

The consequence for the kernel is addressing. There is no KV base address, and
no stride that walks a request's tokens — reading a KV block means reading a
run of page-table entries, then gathering those pages. The page numbers are
runtime data, so this is the one place where the addressing genuinely cannot
be folded into a compile-time constant, and it is why `MGATHER` exists in the
inner loop. The cache itself is read-only here: allocating pages, appending
the current token's K and V, and updating the tables all happen before the
launch and belong to the caller.

## The stages

A single launch mixes requests in different states, and a per-request stage
flag selects what the mask means:

| Stage | `q_len` / `kv_len` | What it computes |
|---|---|---|
| Prefill | `q_len == kv_len` | causal attention from position 0 |
| Chunk prefill | `kv_len >= q_len` | prefix fully visible, in-block causal |
| Decode | `q_len == 1` | all valid KV visible, including this token |

Chunk prefill is prefill split across launches so a long prompt does not
monopolise the device: the first `prefix_len = kv_len - q_len` tokens are
already in the cache and fully visible, and only the new tokens are causal
among themselves. Decode is the degenerate case with a single query row and
nothing to mask.

An explicit stage per request is itself a departure from the upstream varlen
interface, where these are not three modes but three parameter settings of one
kernel — the relationship between `cu_seqlens_q` and the used KV length says
everything the mask needs, and the launch grid is recomputed from the host
every step. Here the kernel image is fixed at compile time and a scalar core
walks the batch itself, so the distinctions it cannot recompute have to be
handed to it.

# 2. The interface: what goes in and what comes out

The whole entry is eight 32-bit words:

```cpp
extern "C" int flash_attention_varlen(
    uint32_t qAddr,
    // q_dtype[q_pie, total_q, 16], read only
    // q_pie * 16 is the number of channels this NoC node owns; the
    // hardware layout requires them split into 16-channel groups (pies)
    uint32_t kPageTableAddr,
    // uint32_t[P + 7], absolute K page numbers, 16 tokens per page
    // a tail block still gathers a fixed page count (8 on the four-core
    // path, 4 on the single-core one), so it reads up to 7 entries past
    // the request's last one; the padding keeps that read legal
    uint32_t vPageTableAddr,   // uint32_t[P + 7], absolute V page numbers
    uint32_t reqMetadataAddr,  
    // int32_t[3, batch]: q_lens, kv_lens, stages
    // q_lens contains each request's Q tokens length
    // kv_lens contains each request's KV tokens length
    uint32_t qPieOffsetsAddr,  // uint32_t[q_pie], channel-group index table
    uint32_t outAddr,          // q_dtype[q_pie, total_q, 16], write only
    uint32_t batchSize,
    uint32_t totalQ);
```
Eight is not a round number, it is the ceiling of the `launchKernel` / fatbin
wrapper. That is why the three per-request arrays are not three arguments but
one `int32[3, batch_size]` block, and why the shapes that could have been
passed — head counts, `head_dim`, the node split — are compile-time template
parameters instead. Everything still in the signature is something the host
genuinely cannot know when the kernel is built.

**Q and O are `[q_pie, total_q, 16]`.** A *pie* is a group of 16 channels, so
one token's pie is 32 bytes, and four consecutive tokens are exactly 128 bytes
— the DMA granule. Nearly every ragged case in this kernel is downstream of
that number. `total_q` is `sum(q_lens)` rounded up to a multiple of 4, as a
contract term rather than something the compute body handles: the output is
written in 4-row windows, and a window running off the end would land in the
next channel group, which is another head's token 0.

**K and V are reached only through page tables.** An entry is an absolute page
number, and the page's address is that number times the compile-time
`page_bytes` — there is no cache base address to add, and none is passed. Each
table carries seven padding entries past its last real one, because a tail
block still gathers a fixed number of pages.

**`qPieOffsets` exists purely because of a compile-time constraint.** The pie
segments of one token block are `total_q * 32` bytes apart, and `total_q` is a
runtime value, while a `TensorView`'s stride must be a constant. Splitting the
load per pie would cost `q_pie` transfers; instead the stride is fixed at the
128-byte granule and the runtime part is moved into `MGATHER` indices, which
are read from memory.

The table is just `p * total_q / 4`, so the obvious question is why the scalar
core does not compute it at entry instead of taking it as an argument. The
arithmetic is not the obstacle: `MGATHER` does not read its indices from
scalar registers at all. They have to be sitting in the engine's gather
parameter area, which is filled by an RDMA from memory — so the table must
exist as *data* before the gather, and a value in a register has no path into
a DMA configuration. The kernel has nowhere to put it: Q, both page tables and
the metadata are read-only, O is the output, and there is no scratch region in
TCM it may write. That makes this a provisional argument rather than a
fundamental one; given a kernel-owned TCM region — and a confirmation that an
RDMA reliably sees a scalar write to it, which has not been verified — the
entry could fill the table itself and drop the parameter.

That the choice is made on transfer count rather than on bytes is worth
stating here, because it recurs: every static DMA instruction in the emitted
kernel occupies *immutable modify slots* on its engine — 128 each for RDMA and
WDMA, only 64 for DLT — and the submission loops are fully unrolled, so one
more transfer in the source is one more permanent site. Site budget, not
bandwidth, is what most of the interface is paying for.

The split between what is fixed and what is passed:

| Compile time | Run time |
|---|---|
| `head_dim`, Q/KV head counts, `nodeUsed` | all five addresses |
| dtypes, `page_bytes`, the pie count | per-request lengths and stages |
| block shapes, L2 slot offsets | `batchSize`, `totalQ`, page numbers |
| every tile layout and valid shape | the buffer slot index, 0 or 1 |

# 3. Splitting the workload, and the loop skeleton on one NoC node

*TBD.* What this section covers:

- **The hardware shape.** A NoC node is one scalar core, a shared TCM and four
  compute cores, each with its own 256 KiB L2 and 16 KiB vector L1. Sixteen
  nodes are launched; `nodeUsed` decides how many actually compute, and the
  rest still take part in the entry/exit sync.
- **Between nodes: split by head and channel.** With enough heads each node
  owns whole heads; with fewer heads than nodes, one head's channels are split
  across neighbouring nodes. Q is assigned by Q-head count, K/V by KV-head
  count, so under GQA the same node can hold a whole Q head and half a KV
  head. The resulting five cases — MHA, GQA local, GQARound, StandRound,
  GQAAllRound — and which of them need a NoC gather before computing.
- What is deliberately *not* done: no head padding, no replicating a whole KV
  head on several nodes, and no cross-node merge of partial softmax state. A
  sharded Q head is recomputed on each node of its group instead.
- **Inside a node: split by Q rows across four cores.** The loop order is
  `request → local Q head → Q row block → KV block`. A full Q block is 64
  rows, 16 per core; unaligned head and tail windows are 4 rows on core 0
  alone, and so is decode.
- **Why every block computes a full 16 rows anyway.** Two compile-time rules
  force it — `TMATMUL` requires fully valid tiles, and the row-broadcast
  instructions require a multiple of 16 valid rows — so `validRows` only
  decides which rows are written back. The cost, and why it is acceptable for
  decode and tail windows.
- **How many ragged blocks there are**: at most one head window, up to sixteen
  tail windows, and why the tail can never return to a full block.
- **KV block size**: 128 tokens (8 pages) on the four-core path, 64 tokens
  (4 pages) on the single-core path. The upper bound is L2 with double
  buffering; the lower bound is `TMASKGEN`, which describes a mask row in
  128-byte units.
- **The loop skeleton.** Pseudocode for one node: the dispatch over requests,
  the per-Q-block `beginAttention` / `accumulate` / `endAttention` triple, and
  the two buffer slots alternating by a *runtime* slot index — compile-time
  slots would double the DMA site count.
- **The L2 budget.** Three 32 KiB groups per slot, 96 KiB a slot, 192 KiB for
  both. Byte ranges that do not overlap are not enough: the A/B/C ports of a
  matmul and the src/dst of a DLT move are concurrent, and two of them in the
  same group is a hardware conflict, so the grouping is itself a
  `static_assert`ed design.

# 4. The pipeline, step by step, in tile API calls

*TBD.* Each stage gets its tile types, its API calls, and the hardware rules
the API checks. The spine is the eleven-step chain `accumulate()` runs per KV
block, but the stages that happen once per Q block come first.

## 4.1 Loading the Q block

- One `MGATHER` rather than `q_pie` separate `TLOAD`s, for the site-budget
  reason from part 2; the index table supplies the runtime stride.
- Q arrives already in the `K'MK16` dimension order the matmul wants, so there
  is no transpose — a case where the layout work was done by whoever wrote the
  cache, not by the kernel.
- Ragged windows: read strictly in bounds, zero the padding rows rather than
  trusting the mask, because an out-of-bounds TCM read is a real fault.

## 4.2 Gathering K and V pages

- Page table → `MGATHER` in RDMA gather mode for full 8-page blocks, per-page
  `TLOAD` for the tail block.
- The seven-entry page-table padding at the end of the table, and why it is in
  the contract: a tail block still gathers a compile-time-fixed number of
  pages.
- The two landing layouts, chosen so the tensor engine can take B straight
  from L2: K as `TileRightL2`, V as a D-major `TileRightSwapL2` so that the
  transpose for `P * V` is done by the operand layout and not by a pass.
- Four-core interleaving in 128-byte stripes, reassembled by the matmul's
  `w_l2wt_remap_en`, versus the single-core path's contiguous block.

## 4.3 Initialising the online-softmax state

- Accumulator and per-row sum to zero, per-row max to a large negative value —
  three chained `TEXPANDS`.
- Why the max is not `-inf`: the DLT immediate generator carries 16 bits and
  repeats them for a 32-bit element, so the kernel writes `0xFF7FFF7F`, which
  starts the recurrence identically.
- Why `m` and `l` are stored as `[1][rows]` row vectors, and the trick of one
  64-byte block serving both as a column vector for row-broadcast operands and
  as a `1 x 16` row-major tile for ordinary vector math.

## 4.4 The eleven steps of one KV block

A table, one row per step, with engine, operation and bytes — then the
constraints that produced that exact shape:

1. Tensor: `S = Q K^T`
2. TDMA: `TMASKGEN` builds the causal/tail mask
3. DLT: `TMOV` S from NZ to ND
4. Vector: `t = S * scale + mask`, `m_blk = rowmax(t)`, `m_new = max(m_blk, m_old)`
5. Vector: `alpha = exp(m_old - m_new)`
6. Vector: `P = exp(t - m_new)`, narrowed to 16 bits on write-back
7. Vector: `l_blk = rowsum(P)`
8. DLT: `TMOV` P from ND to NZ
9. Tensor: `partial = P V`
10. DLT: `TMOV` partial from NZ to ND
11. Vector: `O = alpha * O + partial`, `l = alpha * l + l_blk`

- Why there are three DLT conversions: vector operands must be ND, matmul
  operands are NZ.
- Why `TMATMUL` cannot accumulate into C, which is what forces step 11 to
  exist at all.
- Why steps 4–7 and 11 cannot be one `VecKernel`: a vector task has exactly
  one output group, so kernels are split by output, not by convenience.
- Why `TMOV`'s dtype conversion makes step 6's narrowing free.
- How a 16 x 128 fp32 tile is processed through a 16 KiB L1 — batching, and
  the rule that every `TMOV` in one kernel must have the same batch count.
- The fully masked row, which needs no special case: `m_blk = -inf` gives
  `alpha = 1`, `rowsum(P) = 0`, and the accumulator is left untouched.

## 4.5 The mask

- `TMASKGEN` as a TDMA operation with no source, generating the per-row causal
  boundary from block indices rather than materialising it on the host.
- Three things the mask absorbs at once: per-request causal structure,
  the ragged KV tail, and the padding rows that exist only because every block
  computes 16 rows.
- Chunk prefill: `prefix_len = kv_len - q_len`, fully visible prefix plus an
  in-block causal triangle.

## 4.6 Epilogue: normalise and store

- `O / l` with no divider in the hardware: `TROWEXPANDDIV` is internally a
  reciprocal followed by a row-broadcast multiply, with a bank-disjointness
  rule on the temporary.
- **Bounded write-back.** The output window is 4-row aligned and may cover
  tokens of a neighbouring request, while WDMA cannot write less than 128
  bytes — so the kernel pre-reads the whole window, merges `[firstRow,
  firstRow + validRows)` in L2, and writes the window back whole.
- Why `mergeWindow` is expanded per valid row, and how that expansion is what
  caps the window at 4 rows: N rows means N `TMOV` sites and 2N DLT slots out
  of 64.

## 4.7 Making it overlap

- The dependency graph of one KV block, drawn out: what must serialise
  (3→4→6→8→9→10→11, and step 11 on the previous block's step 11) and what can
  overlap (mask generation, V's gather, the next block's gathers).
- Two slots alternating, dependencies carried across heads and requests; a
  reused slot waits on its own previous write-back, the other slot's load and
  compute overlap freely.
- `seed()` and `drain()`: why the slot handles start from placeholder tasks
  (an empty handle entering a loop PHI is rejected by the backend) and why the
  tail needs two drains (notification counts are fixed at compile time, so the
  last two blocks' missing consumers must be supplied).
- The one `wait` per batch — and the honest caveat that "no waiting" is a
  software statement: CFG buffer handshakes and per-engine outstanding limits
  (16 for the DMA engines, none at all for DLT, Vector and Tensor) can still
  stall the scalar core on a submit.

# 5. What the kernel says about the API, and about the hardware

*TBD.* Short closing section:

- Which parts of the tile API carried their weight: valid-vs-capacity shapes
  for every ragged case, location in the type, operand layouts that absorb the
  transposes, task handles instead of barriers.
- Which hardware rules the API turned into compile errors, and which ones it
  cannot see — the L2 group separation, the DMA site budget, and bank
  disjointness are still budgets the author has to reason about.
- Accuracy, measured: blocking and online softmax contribute about 2e-7 of
  normalised error, while writing P back as bf16 contributes about 1e-3. The
  implementation sits where the baseline predicts, which is the actual
  argument that it is correct.
- What a DSL would still have to decide: block sizes, buffer assignment, the
  work split itself.
