# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Run the staged dual action-angle experiment with query-tube regularization.

This wrapper keeps the tube experiment on the same implementation path as
``ActionAngles_dual.py``. The tube regularizer is enabled by default here via
``AA_DUAL_USE_TUBE=1``; all other ``AA_DUAL_*`` knobs are inherited.
"""

import os

os.environ.setdefault("AA_DUAL_USE_TUBE", "1")
os.environ.setdefault("AA_DUAL_TUBE_ACTION_ONLY", "1")
os.environ.setdefault("AA_DUAL_TUBE_WEIGHT", "0.2")

from ActionAngles_dual import main

if __name__ == "__main__":
    main()
