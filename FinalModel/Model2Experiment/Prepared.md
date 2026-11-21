# Prepared Model 2 population hardware input

The recommended input is
`hardware_runs/model2_population_R65536_S4_P1024_20261121`.
Its portable archive is `model2_population_R65536_S4_P1024_20261121.zip`.
The original P192 input and ZIP remain available as historical artifacts.
No IBM hardware jobs were submitted by this preparation or optimization.

| Setting | Optimized value |
|---|---:|
| System sites | 10 |
| Preparation steps | 23 |
| Constant step | 1.3842105263157896 |
| Original independent paths | 65,536 |
| Shots per path and raw arm/noise factor | 4 |
| Twirl variants per factor | 4, one shot each |
| Readout | Final-time Z populations only |
| Paths per job | 1,024 exactly |
| Jobs / Runtime batches | 64 / 32 |
| Jobs per Runtime batch | 2 |
| PUBs / shots per job | 13,327 / 28,672 |
| Total circuits | 852,928 |
| Evolution shots / control shots | 1,048,576 / 786,432 |
| Total shots | 1,835,008 |

The optimized archive copies the exact original paths.npz bytes. All
65,536 paths and 1,507,328 branch choices were checked against the completed
S=4 Aer records. Every branch choice matches; the largest conditional
population difference is 8.88e-16.
All job memberships partition the same path ensemble, and every record uses Z.
Mitigation seeds, masks, fold factors and per-path shot budgets are preserved.

The new saved-target preview compiled two path groups and controls (41 PUBs).
Its evolution CZ counts remain 460, 576 and 690, with 23 bath resets and
20 measurements. A separate 13,327-PUB cache test repeated two native paths:
write 87.4s, load 26.1s,
peak process RSS 5.25 GiB on Linux.
This verifies representative transport and memory, not live service acceptance.
The ten focused tests pass, including exact archive preservation and refusal
to repack submitted or previously submitted inputs.

RU planning is about 11--13.4 for one or two controller sub-jobs per job,
with 15 suggested for headroom. These are estimates, not a service quote.
Ideal Aer acceptance does not certify hardware or mitigated accuracy.

Source identity: `076ec07ecc2bfd1a2e39f8e1b89992d74d76855e3852e48c2b4e1e8eca2b171b`.

Physical identity: `4fc41e8fe40c9a5e94c0b8ff24afa24e56be7956313796a43ab0d6587e22c827`.

Path archive SHA256: `497affd434e521e21e64ea3cf64fd844a5f2006ed93d36be4da826738a000747`.

See [README.md](README.md), [Packing.md](Packing.md) and [Usage.md](Usage.md).
