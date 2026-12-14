# What differs from TurboFieldfare

Turbo Blackbird forked [TurboFieldfare](https://github.com/drumih/turbo-fieldfare)
at upstream commit
[`f24e598`](https://github.com/drumih/turbo-fieldfare/commit/f24e598)
(2026-12-14). Everything upstream had at that point is here unchanged except
for the items below. Later upstream changes are not merged automatically.

The changes target one workload: a local agent client, such as OpenCode, talking
to `TurboFieldfareServer`. Such a client sends a 10K+ token system prompt and
tool list with every request, opens new conversations often and re-renders or
retries turns. On upstream each of those paid for a full prefill of the prompt,
which took minutes. All measurements below are from an M4 Pro with 24 GB.

## Faster prefill

**Larger prefill chunks, up to 4096 tokens.** Chunked prefill re-reads every
layer's routed experts once per chunk, so fewer, larger chunks read less from
SSD. Upstream caps the chunk at 256; here `--prefill-chunk-tokens` accepts 512,
1024, 2048 and 4096 too, and `auto` on the server means 4096. The sliding KV
ring is sized from the configured chunk, so only a process that asks for a
large chunk pays for it: about 245 MB more than the 128 default at 1024,
585 MB at 2048 and 1.2 GB at 4096. Output is byte-identical across chunk sizes
at 10K tokens. Sent upstream as
[#196](https://github.com/drumih/turbo-fieldfare/pull/196) with a 2048 cap;
4096 exists only here.

**TensorOps matrix multiplies in prefill.** Sliding-window attention, the
shared expert and the routed experts run on the TensorOps matrix primitives
the full-attention path already used, instead of per-query tiles, a per-token
GEMV and one dot product per thread. On a 10,779-token profile, sliding
attention went from 35.7 s to 1.6 s, the shared expert from 17.4 s to 3.0 s
and the routed experts from 36.7 s to 16.4 s. Each path falls back to the old
kernel where TensorOps is unavailable, and each can be switched off for
comparison:

```bash
TURBO_FIELDFARE_PREFILL_SWA_TENSOROPS=0
TURBO_FIELDFARE_PREFILL_SHARED_BATCHED=0
TURBO_FIELDFARE_PREFILL_ROUTED_MPP=0
```

Sent upstream as [#198](https://github.com/drumih/turbo-fieldfare/pull/198).

Together, a cold 10,779-token prefill:

| Build | Chunk | Time |
| --- | --- | --- |
| Upstream | 128 | 287 s |
| Upstream | 256 | 198 s |
| Turbo Blackbird | 1024 | 57 s |
| Turbo Blackbird | 2048 | 40 s |
| Turbo Blackbird | 4096 | 31 s |

After these kernels prefill is bound by re-reading experts from SSD, which is
why the chunk size still matters. At about 110K tokens full attention
dominates and prefill drops to roughly 116 tokens/s.

## Fewer full prefills

**Prompt checkpoint for the system turn** (`--prompt-checkpoint on`, off by
default). The server keeps a copy of the KV for the leading system turn apart
from its single-prefix cache, so a new conversation that opens with the same
system turn restores it and prefills only the rest: 112 s to 2.2 s on a
10.8K-token prompt, identical output. System turns under 1,024 tokens are not
checkpointed; a 10K-token one costs about 0.4 GB. Sent upstream as
[#197](https://github.com/drumih/turbo-fieldfare/pull/197).

**Rewind on a prompt-cache miss** (always on with `--prompt-cache-mode
single-prefix`). When a request in the same conversation shares only part of
the retained prompt, the server rewinds the KV to the longest shared token
prefix instead of prefilling from scratch: 252 s to 3.1 s for a
`history-diverged` miss at 40K tokens. The reach is the sliding ring's slack,
280 tokens for chunks up to 280 and the chunk size above that, so a large
chunk also makes rewinds reach further. A miss further back falls through to
the checkpoint, then to a full prefill. Sent upstream as
[#199](https://github.com/drumih/turbo-fieldfare/pull/199).

A response served from the cache can differ from one after a full prefill once
the conversation is long, because different chunk boundaries change the
floating-point results and greedy decoding diverges after a few tokens. Both
are valid continuations; at 10K tokens they were identical.

See [Local server](OPENAI_SERVER.md#prompt-reuse) and
[Runtime controls](RUNTIME_CONTROLS.md) for the full reference.

## Server setup for an agent client

```bash
swift build -c release --product TurboFieldfareServer
.build/release/TurboFieldfareServer \
  --model /path/to/gemma4.gturbo \
  --max-context 65536 \
  --expert-cache-slots 32 \
  --prefill-chunk-tokens 4096 \
  --prompt-checkpoint on
```

The client's context limit must not exceed `--max-context`. Every extra 16K of
context costs about 320 MiB and every 8 expert-cache slots about 0.75 GiB, on
top of the chunk and checkpoint costs above; 256K context with these settings
runs at about 8.5 GB. The server rejects unknown request fields, including
`reasoning_effort`, so do not configure reasoning variants in the client.

## Memory

Upstream was designed around a ~2 GB budget. Here that is the floor, not a
target: the defaults still fit an 8 GB Mac, and every option that costs more
memory is opt-in and checked against the Mac's RAM before the model loads. The
check adds 3 GiB of headroom for the OS and the page cache that serves expert
reads.

| What | Cost |
| --- | --- |
| Runtime at defaults: weights, 16 expert-cache slots, prefill scratch | about 2 GB |
| Context | 20,480 B per token, about 320 MiB per 16K; with the sliding-window ring, 4K takes about 0.35 GB and 256K about 5.6 GB |
| Expert-cache slots above 16 (up to 32) | about 0.75 GiB per 8 slots |
| Prefill chunk above 128 | 1024: about 245 MB, 2048: about 585 MB, 4096: about 1.2 GB |
| Prompt checkpoint | about 0.4 GB for a 10K-token system turn |

Measured with chunk 4096 and a 16K context, the server peaked at 5.65 GB
during a cold 10.8K-token prefill.

More expert-cache slots were tried and left out. On an M4 Pro with 24 GB,
32K context, 4096-token chunks and the prompt cache off, prefilling an
11.4K-token prompt took 30-31 s with 32 slots, 30-31 s with 64 and 36 s with
128 once warm; decode stayed at 23-31 tokens/s throughout. With a warm page
cache, prefill does not wait on expert reads, so slots beyond 32 buy nothing.
128 slots (every expert, about 13 GB) also took 205-232 s per request until
the slots filled, most likely memory pressure from holding the experts
twice, in the slots and in the page cache. The limit stays at 32.

## What stays the same

The model format, installer, Mac app, CLI and server flags are upstream's, and
products and executables keep their TurboFieldfare names, so an existing
`.gturbo` installation and app settings work as they are. Upstream defaults are
unchanged: without the flags above the server behaves like TurboFieldfare,
apart from the faster prefill kernels and the rewind.
