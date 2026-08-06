# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import importlib


def test_cpp_setup_module_import_has_no_side_effects():
    mod = importlib.import_module("nestynet.optimizer.predictive_lm.cpp_extensions.setup")
    assert hasattr(mod, "main")
