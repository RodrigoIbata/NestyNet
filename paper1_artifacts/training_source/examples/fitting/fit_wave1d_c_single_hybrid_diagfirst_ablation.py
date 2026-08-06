# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import fit_wave1d_c_single_hybrid as baseline

from nestynet.optimizer.gauss_newton_ops import HybridJTJ


def _legacy_hybrid_diag(self) -> object:
    if self._diag is None:
        use_dense = self._prefer_dense_diag and self.explicit is not None and self.has_dense
        self._diag = (self.explicit.diag() if use_dense else self.matfree.diag())
    if self._diag.is_complex():
        self._diag = self._diag.real
    return self._diag


def main() -> int:
    HybridJTJ.diag = _legacy_hybrid_diag
    baseline.SUMMARY_PATH = (
        baseline.EXAMPLE_DIR / "fit_wave1d_c_single_hybrid_diagfirst_ablation_summary.json"
    )
    print(
        "[Wave1d-C single hybrid][ablation] Using legacy HybridJTJ.diag() "
        "behavior (diag before dense)."
    )
    return baseline.main()


if __name__ == "__main__":
    raise SystemExit(main())
