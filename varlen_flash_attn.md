---
layout: page
title: "Varlen Flash Attention with a Tile API"
---

*Outline only — section skeleton, prose to be filled in.*

[A Tile-level API for NPU kernels](tile_api) described the vocabulary: a tile
whose layout and location are part of its type, `TLOAD` / `TSTORE` /
`TMATMUL` / `VecKernel`, and `AsyncTask` handles instead of barriers. This
article is the other half — one real kernel written in that vocabulary,
variable-length paged Flash Attention, from the entry signature down to the
eleven-step chain that runs per KV block.

It is the kernel worth writing up, because it uses every part of the API at
once: ragged tiles, two matmul operand layouts, gather from a page table, an
online softmax carried across blocks in vector registers, and a software
pipeline that overlaps four engines while the scalar core waits exactly once
per batch.

# 1. What varlen paged Flash Attention is

*TBD.* What this section covers:

- Attention in one screen of math; why the naive form materialises an `S x S`
  score matrix that does not fit in 256 KiB of L2.
- Flash Attention as the fix: tile the score matrix along KV, keep a running
  row max `m` and row sum `l`, rescale the accumulator by `exp(m_old - m_new)`
  as each block arrives. One pass, `O(block)` memory.
- **Varlen**: a batch of requests with different lengths, stored packed rather
  than padded — `sum(q_len)` tokens concatenated, with per-request lengths in
  a metadata array. The batch dimension disappears from the layout.
- **Paged**: K and V do not live in a contiguous tensor at all. They live in a
  cache of fixed 16-token pages, addressed through a per-request page table of
  absolute page numbers. The kernel never sees a KV base address; it gathers
  pages.
- The four request stages that share one entry point — prefill, chunk prefill,
  decode, and a `move` passthrough — and what the causal mask means for each.
  A single launch mixes them.
- Why all of this is a *kernel author's* problem rather than a framework's:
  every one of those variations changes the valid shape of a tile, and the
  valid shape is what the DMA engine is configured with.

# 2. The interface: what goes in and what comes out

*TBD.* What this section covers:

- The eight-argument entry `flash_attention_varlen`, and why eight: the
  `launchKernel` / fatbin wrapper has an eight-argument ceiling, so the three
  per-request arrays (q lengths, kv lengths, stage) are packed into one
  `int32[3, batch]` metadata block.
- The five device addresses: Q, K page table, V page table, request metadata,
  O — plus the Q/O channel-group index table, `batchSize` and `totalQ`.
- **Layout.** Q and O are `[q_pie, total_q, 16]`: a *pie* is a group of 16
  channels, so a token's pie is 32 bytes and four consecutive tokens are
  exactly 128 bytes — the DMA granule. Everything ragged in this kernel traces
  back to that 128-byte granule.
- **Why `total_q` is rounded up to a multiple of 4**, and why that rounding is
  a contract term rather than something the compute body handles: a 4-row
  write window that ran off the end would land in the next channel group,
  i.e. another head's token 0.
- **The page-table index table**, the one argument that exists purely because
  of a compile-time constraint: `TensorView` strides must be constants, the
  stride here contains the runtime `total_q`, so the runtime part is moved
  into MGATHER indices instead.
- **DMA site budget**, introduced here because it explains several interface
  decisions. Every static DMA instruction in the emitted kernel consumes
  *immutable modify slots* on its engine — RDMA/WDMA 128 each, DLT only 64 —
  and the task-submitting loops must be fully unrolled. "One more transfer" is
  "one more site", and that is the currency the whole design is spending.
- A table mapping each entry argument to the tile types it becomes inside the
  kernel, so the rest of the article can say `TileLeft` and `TileRightL2`.
- The static/dynamic split: head counts, `head_dim` and `nodeUsed` are
  compile-time; lengths, stages, addresses and the buffer slot index are
  runtime.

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
