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
carried across blocks in L2, and a software pipeline that overlaps six engines
while the scalar core waits exactly once per batch.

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

A NoC node (or PE) is one scalar core, an attached DRAM, and 4 compute cores with
256 KiB of L2 and 16 KiB of vector L1 each. Sixteen nodes are launched;
`nodeUsed` says how many of them compute, and the rest run the entry and exit
sync and nothing else. The scalar core only issues work — every loop below is
a submission loop, not a compute loop.

## Between nodes: heads and channels

Each computing node walks *all* requests and keeps the full `total_q` token
dimension. What is split between nodes is heads: Q by the Q-head count, K and
V by the KV-head count. With at least as many heads as nodes, a node owns
whole heads; with fewer, one head's channels are divided among `T / H`
adjacent nodes, each slice a whole number of 16-channel pies.

Because the two head counts differ under GQA, the same node can hold a whole Q
head and half a KV head — which is what decides whether it can compute alone:

| Case | Q held locally | KV held locally | Needs a NoC gather |
|---|---|---|---|
| MHA | whole head | whole head | no |
| GQA, local | whole head | whole head, shared by several Q heads | no |
| GQARound | whole head | channel slice | K, V |
| StandRound | channel slice | channel slice | Q, K, V |
| GQAAllRound | channel slice | channel slice | Q, K, V |

Three things are deliberately not done. Heads are not padded to make the
division come out. A whole KV head is not replicated into several nodes'
caches. And partial softmax state is never merged across nodes — when Q is
sharded, every node in the group recomputes that head and writes back only its
own channels. The first version implements the local cases; a sharded head
returns a status code rather than pretending.

## Inside a node: Q rows (token dimension) across four cores

The submission order is `request → local Q head → Q row block → KV block`,
with the KV loop innermost because the online softmax state belongs to one Q
block and must stay put while the KV blocks stream past it.

A full Q block is 64 rows, 16 to each core. Everything else runs on core 0
alone in a 4-row window: the head of a request whose first token is not
4-aligned, every tail block once fewer than 64 rows remain, and decode. The
4 is the DMA granule again — four tokens of one pie are 128 bytes.

Those windows are the ragged case, and there are more of them than one expects.
At most one head window per request, since consuming `4 - (start % 4)` rows
makes everything after it aligned. But the tail is bounded only by
`ceil(n / 4)` with `n < 64`: a full block needs 64 remaining rows and the
remainder only shrinks, so a request can end in up to sixteen windows.
`q_len = 63` produces no full block at all.

**Every core computes a full 16 rows regardless.** Two compile-time rules
leave no choice: `TMATMUL` requires fully valid tiles, and the row-broadcast
instructions the online softmax needs require a valid row count that is a
multiple of 16. A full block is four of those tiles, one per core; a 4-row
window is one tile with the extra tokens masked off, and a decode is one tile
to use a single row. `validRows` survives only as the bound on what is written
back. For decode this is nearly free — it
is bandwidth-bound on the KV cache anyway — and for tail windows it is the
price of not having a second code path.

**KV blocks are 128 tokens on the four-core path and 64 on the single-core
one** — 8 and 4 pages. The upper bound is L2 with two slots live; the lower
bound is `TMASKGEN`, which describes a mask row in 128-byte units, so a 16-bit
mask row has to be a multiple of 64 tokens. 64 is therefore the only value the
single-core path can take: 128 does not fit, and 32 cannot be described.

## The loop skeleton

```cpp
for (uint32_t r = 0; r < batchSize; ++r) {
  const RequestWork request{...};              // lengths, stage, cursors
  for (uint32_t h = 0; h < localQHeads; ++h) {
    for (uint32_t q = 0; q < qLen; ) {
      const auto block = queryBlock(request, q);  // 64 rows, or a window
      submitQueryBlock(slot, request, head, block, pipeline, tasks);
      slot ^= 1;                                   // runtime, not a template
      q += block.validRows;
    }
  }
  firstQTokenIdx += qLen;
  pageOffset += pageCount(kvLen);
}
wait(tasks.prevOutput);                            // the only scalar wait
```

and one Q block is the whole of Flash Attention in three calls:

```cpp
auto tasks = beginAttention(slot, ...);            // load Q, init m, l, O
for (uint32_t k = 0; k < kvLimit; k += kvBlockTokens)
  tasks = accumulate(slot, ..., kv, tasks);        // one KV block
outputStored = endAttention(slot, ..., tasks);     // normalise, store O
```

Two details in there matter more than they look. `kvLimit` stops at the last
KV token the block's final row can see, so causal masking saves whole blocks
rather than only zeroing entries. And `slot` alternates at *run time*: the two
buffer slots exist so the next Q block loads while this one computes, but
making the slot a template parameter would compile the pipeline twice and
double its DMA sites, which the 128-slot budget does not allow. The addresses
inside a slot are bound by `TASSIGN` at run time anyway.

## The L2 budget

Each slot is three 32 KiB L2 groups — 96 KiB, 192 KiB for both, out of 256 KiB
per core. The grouping is not an allocation convenience. Non-overlapping byte
ranges are not enough on this hardware: the A, B and C ports of one `TMATMUL`,
or the source and destination of one `TMOV`, are concurrent accesses, and two
of them in the same 32 KiB group is a hardware conflict rather than a
slowdown. The slot layout is solved against that constraint and checked by
`static_assert`, and making every slot an exact number of groups is what keeps
the second slot's regions separated for free.

The grouping also explains why the two block shapes share one set of regions:
the four-core path has 16 rows per core but only a quarter of each KV block,
while the single-core path has the same 16 rows and the *whole* block, so
their worst cases never coincide.

# 4. The pipeline: three calls per Q block

One Q block is the whole algorithm in three calls — `beginAttention` once,
`accumulate` once per KV block, `endAttention` once — and each of them returns
task handles rather than results. A C++ return means *submitted*; what the
handles express is which engine must wait for which.

The state threaded through them is two handles:

```cpp
struct BlockTasks { AsyncTask qReady, stateReady; };
```

`qReady` says the Q tile is resident; `stateReady` rolls forward, each
`accumulate` returning one that covers everything the previous block touched,
which is what makes reusing the temporaries of a slot safe.

## `beginAttention`: Q in, state zeroed

Two things happen, and neither is per KV block. Q is loaded with a single
`MGATHER` — one transfer for all `q_pie` channel groups, the index table from
part 2 supplying the runtime stride — into the `TileLeft` layout the tensor
engine wants. No transpose is needed: Q already sits in TCM in the dimension
order the matmul reads.

Then the online-softmax state is initialised with three chained `TEXPANDS`:
the output accumulator and the per-row sum to zero, the per-row max to a large
negative number. Not `-inf`, because the DLT immediate generator carries only
16 bits and repeats them across a 32-bit element; the kernel writes
`0xFF7FFF7F`, about `-3.4e38`, which starts the recurrence identically.

That state is three things, one entry per query row of the core's tile: `m`,
the largest score the row has seen so far; `l`, the sum of `exp(score - m)`
over every KV block already processed; and `O`, the output accumulated under
the current `m`. They are what replaces the `[n, n]` matrix from part 1 — the
whole memory of the softmax, sixteen rows wide, carried from one KV block to
the next and consumed once at the end. Nothing else survives a block.

`m` and `l` are `[1][16]` row vectors in L2, and the same 64 bytes is read two
ways: as a `ColMajor` column vector when it is the operand of a row reduction
or a row broadcast, and as a `1 x 16` row-major tile for ordinary element-wise
vector math. Two tile types over one address, which the API allows precisely
because layout is a property of the type rather than of the storage.

## `accumulate`: one KV block, eleven steps

This is the heart. Per KV block, in order:

| # | Engine | Operation |
|---|---|---|
| 1 | RDMA | gather the block's K and V pages into L2 |
| 2 | TDMA | `TMASKGEN` builds the causal / tail mask |
| 3 | Tensor | `S = Q K^T` |
| 4 | DLT | `TMOV` S, NZ to ND |
| 5 | Vector | `t = S * scale + mask`, `m_blk = rowmax(t)`, `m_new = max(m_blk, m)` |
| 6 | Vector | `alpha = exp(m - m_new)` |
| 7 | Vector | `P = exp(t - m_new)`, narrowed to 16 bits on write-back |
| 8 | Vector | `l_blk = rowsum(P)` |
| 9 | DLT | `TMOV` P, ND to NZ |
| 10 | Tensor | `partial = P V` |
| 11 | Vector | `O = alpha * O + partial`, `l = alpha * l + l_blk` |

Three hardware facts give it that shape, and they are worth more than the step
list itself:

- **`TMATMUL` does not accumulate into C.** Step 10 can only write a scratch
  tile, which is why step 11 exists as a separate vector pass rather than
  being folded into the multiply.
- **Vector operands must be ND; matmul operands are NZ.** Hence three DLT
  conversions — steps 4, 9, and one on `partial` before step 11. `O` is only
  ever touched by the vector engine, so it stays ND throughout.
- **A vector task has exactly one output group.** Steps 5 to 8 cannot be one
  kernel however much they want to be; they are split by *output*, not by
  convenience. Within one kernel several instructions may still be chained.

In tile API terms the first half reads like this, with the real code's
addresses and guards removed:

```cpp
AsyncTask key   = gather(slot, Layout::keyOffset,   keySource,   stateReady);
AsyncTask value = gather(slot, Layout::valueOffset, valueSource, stateReady);
AsyncTask masked = buildMask<rows, tokens, cores>(maskAddr, plan, stateReady);

TileLeft<Element, rows, qChannels>      query;    TASSIGN(query, qAddr);
TileRightL2<Element, kvChannels, tokens> keyTile; TASSIGN(keyTile, kAddr);
TileAcc<float, rows, tokens>             score;   TASSIGN(score, sAddr);
Tile<TileType::L2, float, rows, tokens>  scoreNd; TASSIGN(scoreNd, sNdAddr);

AsyncTask converted = TMOV(spread<cores>(scoreNd), spread<cores>(score),
                        TMATMUL(spread<cores>(score), spread<cores>(query),
                                keyTile, stateReady, key));

VecKernel reduceKernel(cores, 0);
TMOV(reduceKernel, wideA, scoreNd);          // L2 to vector L1, batched
TROWMAX(reduceKernel, column, wideA);
TMOV(reduceKernel, blockMaxColumn, column);
AsyncTask reduced = reduceKernel.submit(scaled);
```

Three things in there are the article's argument in miniature. The transpose
in `Q K^T` is not a pass — `TileRightL2` is the layout the tensor engine reads
B in, and the gather landed the pages that way. The dependencies are
arguments, not barriers: `TMATMUL` waits for `stateReady` and `key`, `TMOV`
waits for the matmul, and nothing else is said. And `spread<cores>` is the
sharp edge: every tensor and DLT operand has to be wrapped per core, because a
plain tile submits to core 0 only — forget it on one operand and the other
three cores keep their previous contents, silently and without an error.

A fully masked row needs no special case anywhere in the chain. `m_blk` comes
out `-inf`, so `m_new = m`, `alpha = 1`, `rowsum(P) = 0`, and the accumulator
is left exactly as it was — which is what makes the padding rows of a 4-row
window harmless.

## `endAttention`: normalise, then write only what is yours

The division is the interesting half of an otherwise dull step. The hardware
has no divider, so `TROWEXPANDDIV` is internally a reciprocal followed by a
row-broadcast multiply, needing a same-shaped temporary that shares no L1 bank
with the source or destination.

The store is where varlen comes back one last time. The output window is
4-row aligned and may overlap tokens belonging to the neighbouring request,
while WDMA cannot write less than 128 bytes — so the kernel reads the whole
window back from TCM, merges only `[firstRow, firstRow + validRows)` into it
in L2, and writes the window out whole. The merge is a `TMOV` per valid row,
expanded at compile time and selected at run time, which is also why the
window is 4 rows and not 16: N rows means N DLT sites out of a budget of 64.

## What overlaps with what

Within one KV block the chain is mostly serial, and the pipeline comes from
the edges that are *not* there:

```text
 (1) gather K, V     <- previous stateReady
 (2) mask            <- nothing
 (3) S = Q K^T       <- qReady, (1) K, previous stateReady
 (4) S_nd            <- (3)
 (5) m_new           <- (4), (2)
 (6) alpha           <- (5)
 (7) P               <- (4), (5)
 (8) l_blk           <- (7)
 (9) P_nz            <- (7)
 (10) partial        <- (9), (1) V
 (11) O, l           <- (6), (8), (10), and (11) of the previous block
```

Mask generation never waits for the matmul. V's gather only has to beat step
10. The next block's gathers can start once step 5 has read what they would
overwrite. What is strictly serial is `4 → 5 → 7 → 9 → 10 → 11`, plus step 11
on the previous block's step 11 — the online softmax recurrence itself.

Above that, the two slots from part 3 overlap whole Q blocks: while one slot
computes, the other loads, and a slot waits only on its own previous
write-back. The scalar core issues all of it and blocks exactly once, after
the last block, on a single handle whose dependency chain covers both slots.

That the loop needs a `seed` before it and two `drain` calls after it is a
consequence of the same machinery rather than of the algorithm: task handles
entering a loop must be real tasks, and each task's consumer count is fixed at
compile time, so the last two blocks need their missing consumers supplied.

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
