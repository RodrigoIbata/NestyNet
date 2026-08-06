# AI Feynman data for NestyNet Paper I

The large CSV collection is intentionally not committed to GitHub. The exact
archive used for NestyNet Paper I is deposited separately so that it can have
an immutable checksum and a citable data DOI.

> **Zenodo DOI:** [10.5281/zenodo.21390410](https://doi.org/10.5281/zenodo.21390410)<br>
> **Record:** <https://zenodo.org/records/21390410><br>
> **Creator:** Wassim Tenachi<br>
> **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Exact archive

| Property | Value |
|---|---:|
| Filename | `AIF_data_zenodo.tgz` |
| Compressed size | 2,060,232,099 bytes |
| SHA-256 | `8c692d6db840df3ba2c3276cfc445dcfd33d6581ac00b926369533df4d1cd3a2` |
| Uncompressed CSV size | 4,375,422,448 bytes |
| Noise-level directories | `noise_0.000`, `noise_0.001`, `noise_0.010`, `noise_0.100` |
| Files per level | 120 |
| Rows per CSV | 100,000 data rows plus one header |

Paper I uses the 120 files in `noise_0.000`. Those members are byte-for-byte
identical to the canonical noiseless files used for the reported experiments.
Their concatenated contents, in archive order, have SHA-256
`60b1c297d42afa7b13d9d9371d1110b4fe54483b598ba4df7cfd743c401f945f`.

Every CSV stores the target first (`y`) followed by inputs (`x0`, `x1`, ...).
The archive contains the canonical apostrophe spelling
`pb116_12_80' Goldstein_data.csv`; an underscore-spelled copy that may appear
in development trees is a byte-identical compatibility alias, not a 121st
benchmark problem.

This archive contains samples, not trained models. Paper I's accuracy figures
use the native 120-model NestyNet derivative-suite run documented in
`examples/derivatives/NESTYNET_FITS_PROVENANCE.md`; its frozen checkpoints and
suite summary are included in the Paper I reviewer bundle. Reproducing these
fits does not require the Paper III pipeline or NestyNet-SR.

## Install the paper data

From the repository root, download, verify, and install the exact Paper I data:

```bash
python data/fetch_aif_data.py
```

The default download is the archive attached to the permanent Zenodo record.
To use a local copy instead:

```bash
python data/fetch_aif_data.py --archive /path/to/AIF_data_zenodo.tgz
```

The command verifies the byte size, SHA-256, complete archive layout, and safe
member paths before extracting `noise_0.000` directly into `data/`. Existing
CSV files are not replaced unless `--force` is supplied.

To use an explicit URL or a mirror instead:

```bash
python data/fetch_aif_data.py --url \
  'https://zenodo.org/records/21390410/files/AIF_data_zenodo.tgz?download=1'
```

The download is cached under `data/.cache/`. Use `--verify-only` to audit an
archive without extracting it, or `--noise 0.001 --output-dir PATH` to select
one of the other archived levels.

## Citation, provenance, and regeneration

Please cite the version-specific dataset record:

> Tenachi, W. (2026). *AI Feynman problems data, used in NestyNet and
> NestyNet-SR*. Zenodo. <https://doi.org/10.5281/zenodo.21390410>

The static files were provided by Wassim Tenachi from the benchmark materials
used with PhySO. The equation suite is the 120-problem AI Feynman collection
standardized in SRBench. The small `equations.txt` and `pb*_metadata.txt`
files are shipped with the code.

`regenerate_feynman_data.py` remains available for demonstrations. It draws
fresh samples from the same per-variable domains, so its output is
statistically equivalent but **not** sample-for-sample identical to the paper
data. Exact numerical reproduction should use `AIF_data_zenodo.tgz`.

The data archive is a separate research artifact and is not covered by the
repository's MPL-2.0 software license. It is released under CC BY 4.0 as stated
on the Zenodo record.
