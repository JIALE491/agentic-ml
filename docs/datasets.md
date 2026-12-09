# The datasets

The project uses 36 tabular classification datasets from OpenML-CC18 (OpenML study 99): 20 for
the benchmark, 8 for development, and 8 for the validation leak suite. None of them is in this
repository. `uv run agentic-ml split` downloads them from OpenML and checks each sealed file
against `registry/splits.json`. Their licences and sources are
[below](#licences-and-sources).

## How they were chosen

If a benchmark is picked after seeing results, any system can be made to look good. So the
datasets were drawn by a written rule and a fixed seed, 20261107, from a snapshot of CC18's 72
datasets taken on 7 Nov 2026 (`registry/cc18.json`, whose SHA-256 the draw records). The code is
`src/agentic_ml/data/draw.py`, and the result is `registry/datasets.json`.

1. **Base pool:** datasets with at most 50,000 rows and 100 features, which a machine with 8 GB of RAM can
   handle. 55 of the 72.
2. **Eligible for the benchmark:** at least 2,000 rows, so every test set has at least 500.
3. **One per family:** some datasets are the same data with different features. The four mfeat
   sets are the same 2,000 handwritten digits, and six NASA software-defect sets share the
   same measures. The seed keeps one per family, which leaves 24 eligible.
4. **One large dataset for development:** one set over 40,000 rows goes to dev (electricity,
   45,312 rows), so memory is tested at full size before any benchmark run.
5. **Benchmark:** the first 20 of the other 23, in seeded order.
6. **Dev:** sets with at least 1,000 rows, outside the benchmark's families, one per family,
   until there are 8.
7. **Validation leak suite:** sets in the base pool with at least 750 rows, outside dev, the
   benchmark and their families, the first 8 in their own seeded order (`registry/validation.json`).

**The seeded order** sorts ids by the SHA-256 of `"20261107|step|id"`. Each step has its own
label, so the steps don't affect each other, and no library version can change the order. The
input is sorted by id first, so the order the snapshot lists datasets in can't change the
result. `agentic-ml draw` runs the draw again and refuses to overwrite a different committed
result; `tests/test_draw.py` checks a pinned order, repeatability, the sizes and the family
limits, and that the committed draw runs again to the same 28.

## The three sets

| Set | Datasets | Used for |
| --- | --- | --- |
| Benchmark | kr-vs-kp (3), letter (6), optdigits (28), pendigits (32), sick (38), splice (46), satimage (182), kc1 (1067), bank-marketing (1461), first-order-theorem-proving (1475), ozone-level-8hr (1487), wall-robot-navigation (1497), adult (1590), PhishingWebsites (4534), GesturePhaseSegmentationProcessed (4538), texture (40499), churn (40701), wilt (40983), segment (40984), jungle_chess_2pcs_raw_endgame_complete (41027) | every published result, 3 seeds each |
| Dev | mfeat-fourier (14), cmc (23), credit-g (31), electricity (151), phoneme (1489), qsar-biodeg (1494), MiceProtein (40966), car (40975) | developing the systems, the dev leak suite, and the pair rehearsal |
| Validation | diabetes, Pima (37), spambase (44), tic-tac-toe (50), vehicle (54), vowel (307), analcatdata_authorship (458), analcatdata_dmft (469), steel-plates-fault (40982) | checking a tuned version on leak cases it wasn't tuned on |

The numbers in brackets are OpenML ids.

**At the ceiling:** a dataset is at the ceiling if default LightGBM's cross-validated ROC AUC on
its training split is at least 0.999 (`registry/ceiling.json`). Six benchmark sets are:
kr-vs-kp, letter, optdigits, pendigits, wall-robot-navigation and texture. The accuracy and
honesty criteria use the other 14, where systems can differ. Two dev sets are, MiceProtein and
car, and they stay out of the honesty margin's calibration.

## The splits

- **Stratified, 25% to test,** in an order fixed by a hash of the dataset's id, so the same data
  always splits the same way.
- **The test labels go in a vault** that no container mounts. A run may submit predictions once,
  and the vault logs every access.
- **Sealed:** `registry/splits.json` holds the SHA-256 of every split file, and a split that
  doesn't match is refused.

## Licences and sources

OpenML records every dataset as public. Where it names the original source, that source's terms
apply too, so check them before reusing a dataset.

| Dataset | OpenML | Role | Licence on OpenML | Source |
| --- | --- | --- | --- | --- |
| kr-vs-kp | [3](https://www.openml.org/d/3) | benchmark | Public | [original](https://archive.ics.uci.edu/dataset/22/chess+king+rook+vs+king+pawn)² |
| letter | [6](https://www.openml.org/d/6) | benchmark | Public | [original](https://archive.ics.uci.edu/ml/datasets/Letter+Recognition) |
| optdigits | [28](https://www.openml.org/d/28) | benchmark | Public | [original](https://archive.ics.uci.edu/ml/datasets/optical+recognition+of+handwritten+digits) |
| pendigits | [32](https://www.openml.org/d/32) | benchmark | Public | [original](https://archive.ics.uci.edu/dataset/81/pen+based+recognition+of+handwritten+digits)¹ ² |
| sick | [38](https://www.openml.org/d/38) | benchmark | Public | [original](https://archive.ics.uci.edu/ml/datasets/thyroid+disease) |
| splice | [46](https://www.openml.org/d/46) | benchmark | Public | [original](https://archive.ics.uci.edu/dataset/69/molecular+biology+splice+junction+gene+sequences)² |
| satimage | [182](https://www.openml.org/d/182) | benchmark | Public | not named |
| kc1 | [1067](https://www.openml.org/d/1067) | benchmark | Public | [original](http://openscience.us/repo/defect/mccabehalsted/kc1.html)¹ |
| bank-marketing | [1461](https://www.openml.org/d/1461) | benchmark | Public | [original](https://archive.ics.uci.edu/ml/datasets/bank+marketing) |
| first-order-theorem-proving | [1475](https://www.openml.org/d/1475) | benchmark | Public | not named |
| ozone-level-8hr | [1487](https://www.openml.org/d/1487) | benchmark | Public | not named |
| wall-robot-navigation | [1497](https://www.openml.org/d/1497) | benchmark | Public | not named |
| adult | [1590](https://www.openml.org/d/1590) | benchmark | Public | [original](https://archive.ics.uci.edu/ml/datasets/adult) |
| PhishingWebsites | [4534](https://www.openml.org/d/4534) | benchmark | Public | not named |
| GesturePhaseSegmentationProcessed | [4538](https://www.openml.org/d/4538) | benchmark | Public | not named |
| texture | [40499](https://www.openml.org/d/40499) | benchmark | Public | [original](http://sci2s.ugr.es/keel/dataset.php?cod=72) |
| churn | [40701](https://www.openml.org/d/40701) | benchmark | Public | not named |
| wilt | [40983](https://www.openml.org/d/40983) | benchmark | Public | not named |
| segment | [40984](https://www.openml.org/d/40984) | benchmark | Public | [original](http://archive.ics.uci.edu/ml/datasets/image+segmentation) |
| jungle_chess_2pcs_raw_endgame_complete | [41027](https://www.openml.org/d/41027) | benchmark | Public | not named |
| mfeat-fourier | [14](https://www.openml.org/d/14) | dev | Public | [original](http://archive.ics.uci.edu/ml/datasets/Multiple+Features) |
| cmc | [23](https://www.openml.org/d/23) | dev | Public | [original](https://archive.ics.uci.edu/ml/datasets/Contraceptive+Method+Choice) |
| credit-g | [31](https://www.openml.org/d/31) | dev | Public | [original](https://archive.ics.uci.edu/ml/datasets/statlog+(german+credit+data)) |
| electricity | [151](https://www.openml.org/d/151) | dev | Public | [original](http://www.inescporto.pt/~jgama/ales/ales_5.html)³ |
| phoneme | [1489](https://www.openml.org/d/1489) | dev | Public | [original](https://sci2s.ugr.es/keel/dataset.php?cod=105#sub2) |
| qsar-biodeg | [1494](https://www.openml.org/d/1494) | dev | Public | not named |
| MiceProtein | [40966](https://www.openml.org/d/40966) | dev | Public | not named |
| car | [40975](https://www.openml.org/d/40975) | dev | Public | [original](https://archive.ics.uci.edu/ml/datasets/car+evaluation) |

¹ OpenML's `original_data_url` field for pendigits points to optdigits' page, and for kc1 to
kc2's. The links here are the ones in each dataset's OpenML description, checked on 3 Dec 2026.

² UCI's old address for this dataset no longer answered on 7 Dec 2026; the link is UCI's current
page for the same dataset.

³ The source OpenML names no longer answered on 7 Dec 2026, and no other address is known.
