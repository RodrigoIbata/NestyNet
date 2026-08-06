# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
C++ extensions for performance-critical operations in the Predictive LM optimizer.
"""

import logging
import os

import torch  # noqa: F401

# Lazy-load state for the compiled C++ extension.
_cpp_available = None
_pcg_cpp = None
_cpp_error = None
_logger = logging.getLogger(__name__)


def _ensure_loaded():
    global _cpp_available, _pcg_cpp, _cpp_error
    if _cpp_available is not None:
        return
    try:
        from torch.utils.cpp_extension import load

        current_dir = os.path.dirname(os.path.abspath(__file__))
        _pcg_cpp = load(
            name='pcg_solver_cpp',
            sources=[os.path.join(current_dir, 'pcg_solver.cpp')],
            extra_cflags=['-O3', '-march=native', '-ffast-math'],
            verbose=False,
        )
        _cpp_available = True
        _cpp_error = None
    except Exception as e:
        _cpp_available = False
        _pcg_cpp = None
        _cpp_error = e
        _logger.debug("Could not compile C++ PCG solver; falling back to Python implementation: %s", e)


def is_cpp_available():
    """Check if C++ extensions are available."""
    _ensure_loaded()
    return bool(_cpp_available)


def get_pcg_solver():
    """Get the C++ PCG solver if available, otherwise None."""
    _ensure_loaded()
    return _pcg_cpp if _cpp_available else None


def get_cpp_error():
    """Get the last C++ extension load/compile error, if any."""
    _ensure_loaded()
    return _cpp_error

__all__ = ['is_cpp_available', 'get_pcg_solver', 'get_cpp_error']
