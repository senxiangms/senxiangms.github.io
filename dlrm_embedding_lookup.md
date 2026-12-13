---
layout: page
title: "DLRM Sparse Feature Embedding Lookup: the input format"
---

A recommendation model spends most of its memory, most of its network traffic
and a surprising share of its time on one operation: turning a batch of
categorical ids into a batch of dense vectors. Everything else in a DLRM — the
bottom MLP, the feature interaction, the top MLP — is ordinary dense compute
on tensors whose shapes are known at compile time. The embedding lookup is
the part that is neither dense nor fixed-shape, and it is the part that
decides how the model is sharded across GPUs.

This article starts at the input. Before anything can be looked up, the sparse
features of a batch have to be in some concrete layout in memory, and that
layout is `KeyedJaggedTensor` — the single data structure that the whole
TorchRec lookup path is built around. Getting its definition exactly right
makes the rest of the pipeline readable; getting it approximately right makes
every later stage mysterious.

# 1. What the input actually is

One training sample for a recommender is a set of *features*. The dense ones
are floats — age, watch time, price — and they go straight into an MLP. The
sparse ones are categorical: a user id, a device type, the list of videos this
user watched, the list of topics they follow. These arrive as integer ids,
already hashed or remapped into a per-feature range `[0, hash_size)`.

Two properties make them awkward.

**A feature is multi-hot, not one-hot.** `user_id` contributes exactly one id
per sample. `watched_video_ids` contributes however many videos that user
watched — three for one sample, zero for another, four hundred for a power
user. The count is a property of the sample, not of the feature.

**The counts are unrelated across features and across samples.** There is no
single number that describes a batch. A batch of `B` samples with `F` sparse
features has `B * F` independent counts.

So the natural object is not a tensor. For a batch of three samples and three
features it is a ragged (variable length) table:

```text
          sample 0                          sample 1      sample 2
user      [user:7]                          [user:12]     [user:7]
videos    [videos:31, videos:4, videos:88]  []            [videos:7]
topics    [topics:2, topics:5]              [topics:5]    [topics:2, topics:5]
```

The `key:id` spelling is notation, not storage — a bag holds the bare integer,
and the `videos:` half is just the cell it sits in. Writing it out makes
visible the thing that is easiest to lose: `user:7` and `videos:7` are the
same integer `7` and have nothing whatsoever to do with each other. Each
feature has its own id space and its own embedding table, so the integer on
its own is meaningless; it only means something together with the feature it
arrived under. Preserving that pairing — while never storing it per id — is
most of what the layout in section 3 is doing.

Each cell is a *bag*: a variable-length list of ids that will be looked up in
one embedding table and pooled (summed, weighted-averaged, or max-ed) down to
a single vector. The output of the lookup *is* dense and rectangular — `B x F`
vectors, one per cell — but the input is not.

## Why not pad it

The obvious encoding is a `[F, B, L]` int tensor padded to the longest bag,
with a mask. It is the wrong choice here for the same reason padding is wrong
for variable-length attention, only worse.

The length distribution of a behavioural feature is heavy-tailed. The median
user watched a handful of videos; the 99.9th percentile user watched
thousands. `L` is set by the maximum in the batch, so the padded tensor is
mostly padding, and the ratio gets worse as the batch grows — a larger batch
is more likely to contain an outlier. Truncating to a fixed `L` instead throws
away exactly the signal from the most active users.

And unlike attention, nothing downstream is a dense matmul that could absorb
the waste. The lookup is a gather: every padded slot is an address that has to
be masked out of a memory operation, and these ids get *communicated* — in a
sharded model the ids are all-to-all'd to the rank that owns the table before
the lookup happens. Padding would be paid for twice, once on the wire and once
in the gather.

So the ids are packed, and the per-bag lengths are carried alongside as
metadata. That is the jagged layout.

## Why the batch is the column

Drawing features as rows and samples as columns is not a presentational
choice. The two axes are not symmetric.

`F` is a property of the model. The feature list comes from the config, it is
fixed before training starts, and behind each row sits an embedding table that
some rank owns — a row is a unit of storage and a unit of work. `B` is a
property of the run: it changes with the hardware, it differs between training
and inference, and no part of the model is attached to any particular sample.
The stable axis is the one worth putting on the outside.

Flattening the table into a 1-D array then has two options, and that is what
*feature-major* decides. Walk the table row by row and each table's ids land
in one contiguous run. Walk it column by column — sample-major — and sample 0
contributes a few ids to every table before sample 1 starts, so a single
table's ids end up scattered the whole length of the array. Everything
downstream works per table, so feature-major hands each consumer a slice where
sample-major would hand it a gather. Section 3 returns to this once the
sharding is on the table.

# 2. JaggedTensor: one feature

For a single feature, the packed form is two tensors. Take the `videos` row of
the table in section 1 on its own — `[31, 4, 88]`, `[]`, `[7]` across the three
samples:

```text
videos  = [ [31, 4, 88],  [],  [7] ]   the row, as a ragged list

values  = [31, 4, 88, 7]               all ids of all samples, concatenated
lengths = [3, 0, 1]                    how many belong to each sample
```

`values` is 1-D and has no batch dimension at all. `lengths` is 1-D of size
`B`, and it is what reintroduces the batch structure: sample `b` owns the slice
of `values` starting at `sum(lengths[:b])` and running for `lengths[b]`
elements.

That prefix sum is used often enough that it is usually materialised — computed
once, up front, so that reaching any one sample's bag costs two loads instead
of a scan over `lengths`:

```text
offsets = [0, 3, 3, 4]         exclusive prefix sum, size B + 1
```

and then sample `b` is `values[offsets[b] : offsets[b+1]]`. `lengths` and
`offsets` carry identical information; which one is present depends on who
produced the tensor and who consumes it. Kernels overwhelmingly want
`offsets`, because a thread block that is assigned bag `b` can read its start
and end with two loads instead of a scan.

This pair is TorchRec's `JaggedTensor`. An empty bag is representable and
costs nothing: `lengths[1] = 0` above, and sample 1 is a zero-length slice. A
`weights` tensor parallel to `values` may be attached, giving each id a
coefficient for weighted pooling.

# 3. KeyedJaggedTensor: the whole batch

A batch has many features, and the lookup wants all of them in one object so
that one all-to-all, one permute and one kernel launch can serve the lot.
`KeyedJaggedTensor` is `JaggedTensor` with a *key* dimension folded in — the
keys being feature names, in a fixed order.

The constructor, reduced to the fields that matter:

```python
KeyedJaggedTensor(
    keys: List[str],                 # F feature names, order is significant
    values: torch.Tensor,            # 1-D, all ids of all keys, feature-major
    lengths: Optional[torch.Tensor], # 1-D, size F * B
    offsets: Optional[torch.Tensor], # 1-D, size F * B + 1
    weights: Optional[torch.Tensor], # 1-D, parallel to values
    stride: Optional[int],           # B, the batch size
    ...
)
```

The one thing to internalise is the ordering, because every later stage of the
lookup depends on it:

> `values` is **key-major, then batch-major** — the feature-major layout of
> section 1, "key" being TorchRec's word for a feature name. All ids of key 0
> come first, for sample 0 then sample 1 then ... then sample B-1; then all
> ids of key 1, in the same sample order; and so on.

`lengths` is in the same order, so `lengths[f * B + b]` is the number of ids
that sample `b` contributes to key `f`. There is no `[F, B]` reshape anywhere;
the two dimensions are flattened into one axis by convention, and `stride` is
the `B` needed to decode it — it is what puts the feature borders back, since
key `f` owns exactly `lengths[f * B : (f + 1) * B]`.

## The ragged table, encoded

Take the three-sample batch from section 1, with the annotation dropped —
which is the whole point, since a tensor of ids can only hold the integers:

```text
          sample 0      sample 1    sample 2
user      [7]           [12]        [7]
videos    [31, 4, 88]   []          [7]
topics    [2, 5]        [5]         [2, 5]
```

```python
kjt = KeyedJaggedTensor(
    keys    = ["user", "videos", "topics"],
    values  = torch.tensor([7, 12, 7,  31, 4, 88, 7,  2, 5, 5, 2, 5]),
    lengths = torch.tensor([1, 1, 1,   3, 0, 1,       2, 1, 2]),
)
```

`values` is one flat array of twelve ids, cut into three runs by key:

```text
values   [ 7 , 12 ,  7 | 31 ,  4 , 88 ,  7 |  2 ,  5 ,  5 ,  2 ,  5 ]
index      0    1    2    3    4    5    6    7    8    9   10   11
           └── "user" ─┘  └─── "videos" ───┘  └────── "topics" ─────┘
```

and `lengths` has `F * B = 9` entries, one per cell of the ragged table, in
the same key-major order:

```text
 slot | key      sample | lengths  offsets | values slice
------+-----------------+------------------+--------------
   0  | user       0    |    1        0    | [7]
   1  | user       1    |    1        1    | [12]
   2  | user       2    |    1        2    | [7]
   3  | videos     0    |    3        3    | [31, 4, 88]
   4  | videos     1    |    0        6    | []
   5  | videos     2    |    1        6    | [7]
   6  | topics     0    |    2        7    | [2, 5]
   7  | topics     1    |    1        9    | [5]
   8  | topics     2    |    2       10    | [2, 5]
      |                 |            12    |   <- the extra terminator
```

`stride` is 3, so the nine `lengths` entries are read as three groups of
three. Sample 2's `videos` bag is `lengths[1 * 3 + 2] = 1`, starting at
`offsets[1 * 3 + 2] = 6`: `values[6:7] == [7]`.

Note what is *not* in there. There is no per-id key, no table id, no padding,
and no mask. The key of an id is implied entirely by where it sits relative to
the key boundaries, and those boundaries are implied entirely by `lengths` and
`stride`.

The two `7`s, at index 0 and index 6, are the `user:7` and `videos:7` of
section 1. Nothing in `values` tells them apart. What does is index 6 landing
inside the `"videos"` run — a fact that lives in `lengths`, one tensor away
from the id itself.

## Derived metadata

Two of those boundaries get names, because the lookup path asks for them
constantly:

```text
length_per_key = [3, 4, 5]       total ids under each key
offset_per_key = [0, 3, 7, 12]   where each key's slice of values starts
```

`length_per_key[f]` is `sum(lengths[f*B : (f+1)*B])`, and `offset_per_key` is
its exclusive prefix sum. With them, extracting everything belonging to key
`f` is a contiguous slice of `values` — no gather, no copy:

```python
values[offset_per_key[f] : offset_per_key[f + 1]]
```

TorchRec computes these lazily and caches them on the object, along with
`index_per_key`, the `name -> position` dict that turns `kjt["videos"]` into
an integer. The caching matters more than it looks: `length_per_key` needs a
device-to-host sync if `lengths` lives on GPU, so it is computed once and
carried, not recomputed per stage.

## Why key-major

Section 1 argued for this layout on contiguity alone. Sharding is the other
half of the reason. An embedding table is per-feature, and the sharding plan
places each table on a particular set of ranks, so a contiguous run of
`values` is not just one table's ids — it is one rank's entire payload. The
all-to-all that precedes the lookup becomes a bucketisation of that array, and
the lookup kernel for table `f` is handed a pointer and a length rather than
an index list.

Batch-major ordering would be the natural layout for the *output* — `B` rows,
each the concatenation of `F` pooled vectors — and indeed the result of the
lookup is a `KeyedTensor`, which is batch-major and dense. Somewhere between
input and output the layout has to transpose. Doing it key-major at the input
means the transpose happens once, on dense data, at the end.

## Variable batch size, and why dedup causes it

Everything so far assumed one `B` for the whole batch. One thing breaks that
assumption, and it is not an exotic configuration — it is an optimisation that
any serving path wants.

A ranking request scores many candidates for *one* user. Every sample in that
batch carries the same user id, the same user-side features; only the
candidate-side features differ. Looked up naively, the user embedding row is
gathered once per candidate — the same row, from the same table, a hundred
times. The gather is the expensive part of the lookup, so the fix is to not
issue the duplicates: collapse the identical bags within a feature down to
one, look up that one, and expand the result back out afterwards.

Dedup is per feature, though, and that is where the rectangle dies. Take the
batch from section 1 — samples 0 and 2 are the same user, scoring two
different videos:

```text
          sample 0      sample 1    sample 2
user      [7]           [12]        [7]        <- 0 and 2 identical
videos    [31, 4, 88]   []          [7]           all distinct
topics    [2, 5]        [5]         [2, 5]     <- 0 and 2 identical
```

Deduplicating each feature's row independently leaves rows of unequal
length:

```text
user      [7]           [12]                      2 bags
videos    [31, 4, 88]   []          [7]           3 bags
topics    [2, 5]        [5]                       2 bags
```

```text
values  = [7, 12,  31, 4, 88, 7,  2, 5, 5]     9 ids,  was 12
lengths = [1, 1,   3, 0, 1,       2, 1]        7 bags, was 9
```

Nine gathers instead of twelve, and the saving grows with the number of
candidates. But `lengths` is no longer `F * B` entries, the rows no longer
line up into columns, and `lengths[f * B + b]` no longer addresses anything.
`stride` has lost its meaning: there is no single `B` to decode the flattening
with.

## What describes the input instead

Two fields take over.

**`stride_per_key_per_rank`** replaces `stride`. It is a 2-D
`torch.IntTensor` of shape `[F, world_size]`, where entry `[f, r]` is how many
samples key `f` has coming from rank `r` — `[[2], [3], [2]]` for the batch
above, on a single rank. The constructor also accepts the nested
`List[List[int]]` and converts it, but the field is stored as a tensor, and
under `torch.compile` the list form is rejected outright. `stride_per_key()`
is then just a sum along the rank axis: `[2, 3, 2]`.

That vector is what locates each key inside `lengths`. Under a fixed `B` the
key boundaries were `0, B, 2B, ...` — the reason `lengths[f * B : (f+1) * B]`
worked. Now they are the running sum of `stride_per_key` instead:

```text
stride_per_key = [2, 3, 2]            bags per key
                  ↓ cumulative sum
                 [0, 2, 5, 7]         lengths_offset_per_key

lengths        = [1, 1,  3, 0, 1,  2, 1]
                  └ 0:2 ┘ └ 2:5 ┘ └5:7┘
                   user    videos  topics
```

So `lengths` is still cut into one run per key, in the same key-major order as
before; only the way you compute where the cuts fall has changed, from a
multiplication to a prefix sum. TorchRec caches the result as
`lengths_offset_per_key`.

### Why a rank cares about the other ranks' counts

Per *rank* looks like someone else's business, and under a fixed `B` it is:
every rank contributes exactly `B` samples to every key, so the number is
known everywhere in advance and nothing has to be carried. Dedup destroys that
guarantee. Each rank dedups its own slice of the batch independently, so how
many bags rank `r` holds for key `f` depends on which duplicates happened to
land there. It is data now, not configuration.

And it is data the other ranks need, because of the shape of the sharded step.
Each rank reads its own slice of the global batch but owns only some of the
tables, so before any lookup the ids are all-to-all'd — and the rank owning
table `f` ends up holding key `f` for the *entire* global batch, laid out as
one chunk per source rank. Slicing that buffer back into chunks needs the
counts. The return trip needs them more: the pooled vectors have to go home to
the rank whose samples produced them, so the sender needs to know, per
destination rank, how many rows of each feature to send back. TorchRec gets
that by transposing this very field into `batch_size_per_rank_per_feature`
the moment the input all-to-all lands.

**`inverse_indices: Tuple[List[str], torch.Tensor]`** is how the batch gets
put back together. The tensor is `[F, B]` — for each feature, which surviving
bag each of the original `B` samples was folded into:

```text
user     [0, 1, 0]      samples 0 and 2 both map to bag 0
videos   [0, 1, 2]      nothing collapsed
topics   [0, 1, 0]
```

The lookup emits one pooled vector per surviving bag, so its output is ragged
too, and these indices expand it back out. `B` rows, not `F` — the axes flip
at this point. The input table has features as rows and samples as columns,
but the dense part of the model wants one row per *sample*: the batch-major
`KeyedTensor` met earlier, `B` rows with `F` pooled vectors side by side in
each. Expanding by `inverse_indices` is what refills those `B` rows
from the smaller deduped set. The dedup is invisible from the outside; only
the gather count changed.

`length_per_key` and `offset_per_key` come through better than `stride` did,
but not untouched. Their values obviously move: fewer ids under a key means a
smaller total, so `[3, 4, 5]` becomes `[2, 4, 3]` for the batch above, and
`offset_per_key` follows it to `[0, 2, 6, 9]`. The computation grows a branch
too — the fixed path is `lengths.view(F, B).sum(dim=1)`, which needs the
rectangle, so the variable path has to split `lengths` by `stride_per_key`
first.

What survives is what they *mean*, and that is why nothing downstream notices.
They were always per key and never per sample: `length_per_key[f]` is still
the number of ids under key `f`, `offset_per_key[f]` is still where key `f`'s
slice of `values` begins, and the lookup for table `f` still receives its ids
as one contiguous slice. Dedup shrinks the slices; it does not change what a
slice is. Compare that with `stride`, which does not survive in any sense —
there is no single `B` left for it to be.

Most code paths treat variable stride as a separate branch — TorchRec calls it
VBE, variable batch embedding. It is the branch the rest of this series
follows.

