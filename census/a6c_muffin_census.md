| group | models |
|---|---|
| source-valid | 179 |
| no stock h5 (generation failure) | 58 |
| stock h5 but source-side incomplete stock artifacts | 28 |
| stock h5 but source-side detection-phase training crash | 25 |

| target outcome of the 179 source-valid | models |
|---|---|
| target_fail@load | 151 |
| ok | 28 |

| dataset | source-valid | cross-version invalid |
|---|---|---|
| cifar10 | 33 | 28 |
| mnist | 37 | 30 |
| fashion_mnist | 34 | 30 |
| imagenet | 26 | 21 |
| sinewave | 27 | 23 |
| price | 22 | 19 |
| **all** | **179** | **151 (84.4%)** |

| mechanism (coarse) | models |
|---|---|
| removed layer class + wrapper | 60 |
| removed layer class | 53 |
| wrapper-nested legacy config | 38 |
| ok | 28 |

| mechanism (fine, top 25) | models |
|---|---|
| `both` | 60 |
| `ok` | 28 |
| `Unknown layer: LocallyConnected2D` | 21 |
| `Unknown layer: LocallyConnected1D` | 17 |
| `Unknown layer: ThresholdedReLU` | 15 |
| `wrapper: TimeDistributed` | 15 |
| `wrapper: Bidirectional` | 13 |
| `wrapper: Bidirectional+TimeDistributed` | 10 |
