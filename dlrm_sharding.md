---
layout: page
title: "DLRM Embedding Sharding: cutting tables and putting them back together"
---

[The input format](dlrm_embedding_lookup) ended with a batch of sparse ids
packed into a `KeyedJaggedTensor` and a promise that the ids would be sent
somewhere before being looked up. This article is about *where* — how the
embedding tables are cut up and spread across ranks, what each way of cutting
costs, and what happens to the hundreds of pieces once they land.

The second half is the part that tends to be skipped. Choosing a sharding type
is a planning decision made once; fusing the shards that end up on a rank into
as few kernels as possible is what the step actually runs as, and it is where
innocuous-looking differences between tables turn into launch overhead.

# 1. What gets sharded, and along which axes

A DLRM has two kinds of parameters and they want opposite treatment.

The dense part — bottom MLP, interaction, top MLP — is a few million
parameters. It is replicated on every rank, each rank runs it on its own slice
of the batch, and gradients are all-reduced. Ordinary data parallelism.

The embedding tables are the other 99.9%. A single table is
`[num_embeddings, dim]`: one row per id the feature can take, each row a
vector of `dim` floats. `num_embeddings` is the size of that feature's id
space — the `[0, num_embeddings)` range the previous article said ids arrive
already remapped into. How they get remapped is a separate problem from
sharding and has several answers. TorchRec's
`MCHManagedCollisionModule` and friends, which maintains a remapping
dynamically and evicts by LFU or LRU as the id space drifts. The field is
often still called `hash_size` out of habit.

What sharding cares about is only that the number is fixed in advance and
large. For a user or a video id it is routinely hundreds of millions, which
makes one table tens of gigabytes on its own; a realistic model is hundreds of
gigabytes to tens of terabytes of embeddings across a few hundred tables.

Replicating that is not an option, so the tables are split across ranks and
then left where they are. The ids move instead. A rank that needs an embedding
does not fetch the row; it sends the id to the rank holding that row, which
looks it up, pools it, and sends the resulting vector back.

That is the reverse of what the dense part does, where the parameters are
copied to wherever the data happens to be — and the reason is simply volume.
One batch's ids for a table are a few hundred kilobytes. The table is tens of
gigabytes. Whichever of the two has to cross the network, you want it to be
the ids. The round trip is the all-to-all the previous article kept pointing
at.

So a table has to be assigned to ranks. It is a 2-D tensor, which gives two
axes to cut along, and cutting is optional:

```text
                    dim
          ┌──────────────────────┐
          │                      │    cut along dim      -> column-wise
hash_size │     one table        │    cut along rows     -> row-wise
          │   [hash_size, dim]   │    cut along both     -> grid
          │                      │    do not cut         -> table-wise
          └──────────────────────┘    copy everywhere    -> data-parallel
```

The piece that lands on a rank is a *shard*. A **sharding type** is a rule for
turning one table into shards and deciding which rank gets which, and TorchRec
has seven of them, in `ShardingType`.

What separates them is not really how the tensor is divided. It is what each
rank ends up able to compute on its own, which decides what collective is
needed to finish the job. Keep one question in mind for each type: *after the
lookup, is a rank's output a finished pooled vector, or only part of one?*

# 2. The sharding types

## DATA_PARALLEL

The table is not cut. Every rank holds a full copy.

No ids need to move, because every rank can serve any id in its own batch
slice, and the output is finished on the spot — no output collective either.
The price is paid in the backward pass: the gradients have to be all-reduced
across every rank, and memory is multiplied by the world size.

This only makes sense for tables small enough that replicating them is
cheaper than communicating them — a few thousand rows, say a country code or
a device type. It is the exception, not a serious option for the tables that
motivate sharding in the first place.

## TABLE_WISE

The whole table sits on exactly one rank. A bit like expert parallel, except the routing is static: a feature always goes to the same rank, and only the volume varies per batch.

```text
rank 0: table A (all of it)
rank 1: table B, table C
rank 2: table D
```

The ids for table A are all-to-all'd to rank 0, rank 0 looks all of them up
and pools them, and the finished vectors are all-to-all'd back
(`KJTAllToAll` in, `PooledEmbeddingsAllToAll` out). A rank's output for a
sample is complete: it owns every row that sample could have hit, so nothing
needs summing afterwards.

That simplicity is the whole appeal. The problem is granularity. The unit of
placement is an entire table, so memory balance is a bin-packing problem with
large, indivisible items, and more importantly *load* follows the table: if
one table is queried ten times as often as the rest, the rank holding it is
busy while the others wait. Hot tables are exactly what real models have.

## ROW_WISE

The rows are split across all ranks by range. With `W` ranks:

```text
block_size = ceil(hash_size / W)        # rw_sharding.py
rank of id = id // block_size
```

For `hash_size = 1000` and `W = 4`, rank 0 owns rows `0..249`, rank 1
`250..499`, and so on. Every rank holds a slice of every row-wise table.

The input side is where the previous article's bucketisation happens for real:
each id in the KJT is bucketised by `id // block_size` and sent to the rank
owning that range. Because a bag's ids are scattered over the row space, the
ids of one bag end up on *different ranks* — and this is the consequence that
defines row-wise sharding:

```text
bag = [31, 4, 88, 7]  ->  rank 0 pools rows 4, 7, 31      partial sum
                          rank 1 pools row  88            partial sum
                          true result = sum of both
```

A rank cannot finish a pooled vector by itself. It produces a partial sum over
the rows it happens to own, and those partials have to be added across ranks.
So the output collective is not an all-to-all but a **reduce-scatter**
(`PooledEmbeddingsReduceScatter`): sum the partials, and scatter the result to
whichever rank owns that sample.

In exchange, row-wise is the only type that balances naturally. Memory is
divided evenly regardless of table size, and a hot table's traffic is spread
over every rank instead of landing on one. It is the default for large tables
for that reason. The costs are the reduce, and the fact that every rank is
involved in every table.

## COLUMN_WISE

The embedding dimension is cut instead. A `[hash_size, 256]` table becomes
four `[hash_size, 64]` shards.

Each shard is a complete table of its own — full height, fewer columns — which
is why TorchRec implements column-wise *as* table-wise over the column shards
(`BaseCwEmbeddingSharding` extends `BaseTwEmbeddingSharding`). Both dists are
table-wise's classes, reused unchanged:

```python
# cw_sharding.py, CwPooledEmbeddingSharding
create_input_dist  -> TwSparseFeaturesDist(pg, self.features_per_rank())
create_output_dist -> TwPooledEmbeddingDist(pg, dim_sum_per_rank, callbacks=...)
```

```text
bag = [31, 4, 88, 7]  ->  rank 0 pools cols 0..63    of all four rows
                          rank 1 pools cols 64..127  of all four rows
                          true result = concat
```

### Input distribute: the same ids, sent more than once

Every rank holding a column shard needs *all* the ids of that feature. Each
one has every row of the table, just not every column, so there is nothing to
split — the ids are replicated across the shard holders instead.

Replicated does not mean broadcast. The collective is still a single
all-to-all, and every rank still sends only its own batch slice; what changes
is that the slice appears once per column shard in the send buffer. Two ranks,
one feature split over both, local batch of two:

```text
rank 0 local batch:  s0 -> [7, 3]   s1 -> [9]
rank 1 local batch:  s2 -> [5]      s3 -> [1, 8]

rank 0 sends  [7,3,9] -> rank 0   and  [7,3,9] -> rank 1
rank 1 sends  [5,1,8] -> rank 0   and  [5,1,8] -> rank 1

both ranks end up with the same global batch: [7,3,9] + [5,1,8]
```

`KJTAllToAll` knows none of this. The duplication happens earlier, in the
permute that precedes the split. Each column shard is built as its own
`ShardedEmbeddingTable` carrying the same feature names (`_shard`,
`cw_sharding.py`), so `feature_names()` lists the feature once per shard and
`_features_order` ends up holding the same source index twice:

```text
feature_names   = ["f_a", "f_a"]          # one entry per column shard
_features_order = [i(f_a), i(f_a)]        # the same index, twice
features_per_rank = [1, 1]                # one each to rank 0 and rank 1
```

`permute_2D_sparse_data` is a gather, so a repeated source index copies the
row. By the time the all-to-all sees the KJT there are simply two features,
each bound for one rank — indistinguishable from table-wise.

That is what column-wise costs: input traffic multiplied by the number of
column shards.

### Output dist: all-to-all, then a permute

The return trip is table-wise's `PooledEmbeddingsAllToAll` again. No reduce is
needed, because the shards hold different columns rather than partial sums of
the same vector, so the pieces only have to be concatenated. This is the line
that separates column-wise from row-wise.

What column-wise adds is a permute, attached as a callback that runs after the
collective:

```python
embedding_permute_op = PermutePooledEmbeddingsSplit(
    self._embedding_dims, self._embedding_order, device=device
)
callbacks = [embedding_permute_op]
```

The all-to-all delivers its payload in rank order — everything rank 0 returned,
then everything rank 1 returned. A `KeyedTensor` needs key order, and the two
halves of a table have to be adjacent before they can be read as one vector:

```text
after a2a:      [A lo | B lo | A hi | B hi]
                 <- rank 0 ->  <- rank 1 ->
after permute:  [A lo | A hi | B lo | B hi]
                 <- table A ->
```

The permute is skipped entirely when the order already happens to come out
right (`if self._embedding_order != list(range(len(self._embedding_order)))`).

What it buys is a way to break up a hot table without a reduce, and a way to
place a table that is too wide for one device. It is also the only type whose
shard count is a free parameter: the shard width is the smallest multiple of 4
at or above `min_partition` that divides `dim` (`_find_base_dim`,
`sharding_plan.py`), so the knob is a floor you set, not a search the planner
runs. Left unset it defaults to `MIN_CW_DIM = 128`, and when nothing in the
range divides `dim` the width falls back to `dim` itself — one shard, no split.

## TABLE_ROW_WISE and TABLE_COLUMN_WISE

These are the two-level versions, and they exist because the network is not
flat. Inside a node, eight GPUs talk over NVLink; between nodes they talk over
something an order of magnitude slower.

`TABLE_ROW_WISE` confines a table to a single node and shards it row-wise
*within* that node. The partial sums are then reduced over the intra-node
process group, and only the finished vectors cross the node boundary:

```text
reduce-scatter on intra_pg   (within the node, fast)
      then
all-to-all     on cross_pg   (between nodes, slow, smaller payload)
```

That is the trade: you give up global row-wise balance — the table's memory
and load are confined to one node — and in return the expensive collective
runs on the fast fabric and the slow one carries pooled vectors instead of
partial sums. `TABLE_COLUMN_WISE` is the same construction with the columns.

## GRID_SHARD

Both axes at once: the table is cut column-wise across nodes, and each column
block is then cut row-wise across the GPUs inside its node. One column block
per node, `local_world_size` row slices within it. It exists for tables that
are both very tall and very wide.

On 8-GPU nodes, a `[400M, 256]` table with `min_partition = 128` gives two
column blocks, each landing on one node and split eight ways by row:

```text
node 0: cols 0..127          node 1: cols 128..255
  gpu 0  rows      0.. 50M     gpu  8  rows      0.. 50M
  gpu 1  rows    50M..100M     gpu  9  rows    50M..100M
  ...                          ...
  gpu 7  rows   350M..400M     gpu 15  rows   350M..400M
```

Sixteen shards of `[50M, 128]`. Grid needs at least as many nodes as column
blocks — on a single node there is only one block, and it collapses into
table-row-wise.

The collectives are table-row-wise's, because the shape is the same:
`TwRwSparseFeaturesDist` on the way in; on the way out a
`PooledEmbeddingsReduceScatter` inside the node to sum the row partials, then
a `PooledEmbeddingsAllToAll` across nodes to gather the column halves
(`GridPooledEmbeddingDist`).

It is also the least used type. The planner will consider it, but few tables
are extreme on both axes, and the inference sharders do not support it at all
— `BaseQuantEmbeddingSharder` offers table-wise, row-wise and column-wise only.

## The seven types side by side

```text
type             cut       input dist        output dist      balances
---------------------------------------------------------------------
DATA_PARALLEL    none      none              none (allreduce  no (replicated)
                                             in backward)
TABLE_WISE       none      all-to-all        all-to-all       no
ROW_WISE         rows      bucketise + a2a   reduce-scatter   memory + load
COLUMN_WISE      dim       replicate to      all-to-all       memory
                           column holders    (concat)
TABLE_ROW_WISE   rows,     all-to-all        rs intra,        within a node
                 in node                     a2a cross
TABLE_COL_WISE   dim,      replicate         a2a intra,       within a node
                 in node   in node           a2a cross
GRID_SHARD       rows +    bucketise + a2a   rs in node,      both axes
                 dim       in node           a2a cross node
```

The row that matters most is the output column. **Row-wise reduces because a
rank holds part of each vector's inputs; column-wise concatenates because a
rank holds part of each vector's outputs; table-wise does neither because a
rank holds all of both.** Everything else follows from that.

# 3. From shards to kernels: fusing what lands on a rank

A plan assigns shards to ranks. A rank in a real model ends up holding
hundreds of them — a row-wise slice of fifty tables, two column shards, a
handful of whole small tables.

Running one lookup kernel per shard would be hundreds of launches per step,
each one a gather too small to saturate anything. So the shards on a rank are
fused: many of them are concatenated into one weight buffer and served by a
single FBGEMM `TBE` call — *Table-Batched Embedding*, the fused kernel
family whose training-side class is `SplitTableBatchedEmbeddingBagsCodegen`.
This is *table batching*, and it is why the embedding step is a handful of
kernels rather than hundreds.

The fusing happens in two stages, and the first one is not negotiable.

## First, grouped by sharding type

Shards are grouped by sharding type before anything else, in a plain dict
(`sharding_type_to_sharding_infos`, built in
`ShardedEmbeddingBagCollection.__init__` — this stage is not `group_tables`,
which comes later). TorchRec builds one
`EmbeddingSharding` object per sharding type in the plan —
`TwPooledEmbeddingSharding`, `RwPooledEmbeddingSharding`, and so on — and each
one owns its own tables, its own input dist and its own output dist.

This is forced rather than chosen. A row-wise shard's output must go through a
reduce-scatter and a table-wise shard's through an all-to-all; they cannot
share a collective, so they cannot share a lookup. A model using three
sharding types runs three independent input dists, three lookups and three
output dists, and their results are concatenated at the end.

## Then, grouped by what the kernel locks in at construction

Within one sharding type, on one rank, `group_tables` buckets the shards into
`GroupedEmbeddingConfig`s — one TBE each. Two shards land in the same group
only if they agree on every component of the grouping key:

```python
grouping_key = (
    table.data_type,                        # fp32 / fp16 / int8 ...
    table.pooling,                          # SUM / MEAN / NONE
    table.has_feature_processor,
    tuple(sorted(group_fused_params.items())),   # optimizer and its args
    _get_compute_kernel_type(table.compute_kernel),
    bucketer.get_bucket(table.local_cols, table.data_type),
    _prefetch_and_cached(table),
    ...
)
```

The docstring on `group_tables` says it groups by data type, pooling and
compute kernel, which undersells it; the key has about a dozen components.
Each one is there because a TBE bakes that property into the kernel it
generates:

- **data type** sets the element size and the load path.
- **pooling mode** is compiled into the kernel — a summing kernel and a
  meaning kernel are different code.
- **compute kernel** is where the weights live and how they are updated:
  `FUSED` (HBM), `FUSED_UVM` (host memory), `FUSED_UVM_CACHING` (host memory
  with an HBM cache), `KEY_VALUE` (SSD), the quantised inference variants.
  A table in HBM and a table on SSD obviously cannot be one buffer.
- **fused params** carry the optimizer and its hyperparameters. TBE fuses the
  optimizer update into the backward kernel, so one TBE means one optimizer
  configuration. Giving a table its own learning rate splits it off into its
  own kernel.
- **embedding dimension**, but only sometimes — tables of different widths are
  normally grouped anyway, and are separated by dimension only when prefetch
  and caching are on, where the cache wants uniform rows.

A group's weights are concatenated into one buffer and the member tables are
addressed by offset. `GroupedEmbeddingConfig` carries the bookkeeping that
makes this work: `feature_hash_sizes()` repeated per feature,
`dim_sum()` for the output width, `num_features()`.

The practical consequence is worth stating plainly. **Table attributes are not
free-form metadata; they partition your kernels.** Two tables that differ only
in that someone set `pooling=MEAN` on one and `SUM` on the other cannot share
a TBE, and neither can two tables whose optimizers differ in a single
hyperparameter. A model with a hundred carefully individualised tables can
easily end up with thirty TBEs where five would do. Keeping table
configurations uniform is a performance decision, not a stylistic one.

# 4. Who chooses: the planner

Nothing above says which sharding type a given table should get. That is the
planner's job, and it is a search rather than a rule.

**Enumerate.** For every table, for every sharding type its sharder allows,
for every compute kernel that type allows, compute the resulting shard sizes
and offsets. Each combination is a `ShardingOption`, and together they are the
search space. `ParameterConstraints` prunes it per table — this is where you
pin a table to `ROW_WISE`, or restrict column widths with `min_partition`, or
supply `pooling_factors`, the average bag size per feature, which the cost
model needs and cannot guess.

**Propose.** A proposer emits a candidate assignment of one option per table.
The defaults run several with different biases — `GridSearchProposer`,
`GreedyProposer` twice (by depth and by width), `UniformProposer` — and there
are specialised ones, including a dynamic-programming proposer and one that
scales up UVM caching to fill spare HBM.

**Partition.** The partitioner assigns the proposed shards to actual ranks
under the memory constraint, either `GreedyPerfPartitioner` or
`MemoryBalancedPartitioner`. A proposal that cannot fit raises, and the
proposer is told so.

**Rate, and loop.** A performance model scores the resulting plan; the best
score seen wins. Every proposal, successful or not, is fed back to the
proposer so it can adjust:

```python
plan = self._partitioner.partition(proposal, storage_constraint)
perf_rating = self._perf_model.rate(plan=plan)
if perf_rating < best_perf_rating:
    best_perf_rating = perf_rating
    best_plan = copy.deepcopy(plan)
proposer.feedback(partitionable=True, plan=plan, perf_rating=perf_rating, ...)
proposal = proposer.propose()
```

The output is a `ShardingPlan`: for each table, a sharding type and a list of
shards with their sizes, offsets and owning ranks. Everything in sections 2
and 3 is downstream of it — the plan picks the types, the types pick the
collectives, and the grouping decides how many kernels the collectives are
wrapped around.
