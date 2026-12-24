# Experiments

Measured results from Ferrite's own engine. Each experiment has a write-up with the exact commands,
the raw logs it was computed from (`<experiment>/data/`), and a script that regenerates every chart
and table from those logs. Nothing in a write-up is typed in by hand from memory.

| # | question | result | write-up |
|---|----------|--------|----------|
| 01 | Which "modern" transformer upgrades (RMSNorm, RoPE, SwiGLU, grouped-query attention) actually matter at small scale? | At 0.82M params on character-level text, with 2,500 steps: RoPE −0.111 and SwiGLU −0.097 nats/char val loss, all combined (Llama-style) −0.181. RMSNorm (+0.012) and GQA (+0.004) are within the baseline's seed noise (sd 0.009, spread 0.018 over 3 seeds). One seed per variant. | [01-modern-upgrades.md](01-modern-upgrades.md) |
