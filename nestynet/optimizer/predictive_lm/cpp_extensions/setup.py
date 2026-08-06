# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

# Get the directory containing this setup.py
current_dir = os.path.dirname(os.path.abspath(__file__))

def main():
    setup(
        name='pcg_solver_cpp',
        ext_modules=[
            CppExtension(
                name='pcg_solver_cpp',
                sources=[os.path.join(current_dir, 'pcg_solver.cpp')],
                extra_compile_args={
                    'cxx': ['-O3', '-march=native', '-ffast-math']
                },
            )
        ],
        cmdclass={
            'build_ext': BuildExtension
        }
    )


if __name__ == "__main__":
    main()
