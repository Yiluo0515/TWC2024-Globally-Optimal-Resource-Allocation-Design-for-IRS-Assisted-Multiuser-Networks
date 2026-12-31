# Four-element master comparison

Run `python run.py four`. The experiment fixes the first bit, normalizes power to the all-zero configuration, and compares master strategies at 10 dB with relative tolerance 1e−6. The baseline uses an affine minorant of the GBD quadratic cut.

With flips d relative to the generating point, the quadratic cut expands to Pᵢ + 4 Σ Rₙₘ(dₙ XOR dₘ) over unordered pairs. Drop positive terms and replace XOR by the sum of flips in negative terms. This preserves validity and tightness at the current vertex. Every cut is checked at all eight configurations.

| Master | Mean queries | Mean master solves | Mean separation LPs | Closed cases |
|---|---:|---:|---:|---:|
| MILP | 7.97 | 7.97 | 0 | 100/100 |
| LP | 8 | 8 | 0 | 0/100 |
| Split cuts | 7.96 | 58.83 | 50.87 | 100/100 |
| Exact hull | 8 | 1 | 0 | 100/100 |

The LP baseline queries the nearest unseen vertex at a fractional solution. Split cuts come from a perspective LP for the two branches of a fractional bit. The exact hull requires all eight powers in advance. Master timings in results.csv exclude precomputed beamforming and initial cut generation. See trace.csv for the sequence of bounds.
