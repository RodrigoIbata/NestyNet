# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import argparse
import os
import sys

import numpy as np
import pandas as pd
import sympy


def _detect_symbols(expr: sympy.Expr):
    symbols = sorted(list(expr.free_symbols), key=lambda s: s.name)
    if not symbols:
        raise ValueError("No variables found in expression. Use x0, x1, ...")
    return symbols


def _make_y_column_names(y_prefix: str, n_out: int, complex_mode: str, y_is_complex: list[bool]):
    names = []
    for k in range(n_out):
        base = y_prefix if n_out == 1 else f"{y_prefix}{k}"
        want_split = (complex_mode == 'split') or (complex_mode == 'auto' and y_is_complex[k])
        if want_split:
            names.extend([f"{base}_re", f"{base}_im"])
        elif complex_mode == 'real':
            names.append(f"{base}_re")
        elif complex_mode == 'imag':
            names.append(f"{base}_im")
        elif complex_mode == 'abs':
            names.append(f"{base}_abs")
        elif complex_mode == 'angle':
            names.append(f"{base}_angle")
        else:
            names.append(base)
    return names


def generate_dataset(expressions, output_path: str, n_samples: int = 10000,
                     x_min: float = 1.0, x_max: float = 5.0, seed: int = 42,
                     y_prefix: str = 'y', complex_mode: str = 'auto'):
    """Generate a CSV dataset from one or more SymPy expressions.

    The output format matches `nestynet.dataloader.get_csv_data_as_pandas`:
      - all y* columns first
      - then x* columns

    Complex outputs
    --------------
    `complex_mode` controls how complex-valued expressions are written:
      - auto   : split into *_re/_im only when output is complex
      - split  : always write *_re/_im
      - real   : write only the real part as *_re
      - imag   : write only the imag part as *_im
      - abs    : write |y| as *_abs
      - angle  : write arg(y) (radians) as *_angle

    Notes
    -----
    Writing complex numbers directly into CSV is brittle (parsing is ambiguous),
    so the default is to split into real/imag columns.
    """
    np.random.seed(seed)

    # Parse expressions
    exprs = []
    for s in expressions:
        try:
            exprs.append(sympy.sympify(s))
        except sympy.SympifyError as e:
            print(f"Error parsing expression '{s}': {e}")
            sys.exit(1)

    # Union of symbols across expressions
    sym_set = set()
    for e in exprs:
        sym_set |= set(_detect_symbols(e))
    symbols = sorted(list(sym_set), key=lambda s: s.name)
    var_names = [s.name for s in symbols]

    print(f"Detected variables: {var_names}")

    # Generate random input data
    data_x = {var: np.random.uniform(x_min, x_max, n_samples) for var in var_names}
    df_x = pd.DataFrame(data_x)

    # Evaluate expressions
    y_cols = {}
    y_is_complex = []
    y_blocks = []

    for k, expr in enumerate(exprs):
        f = sympy.lambdify(symbols, expr, modules="numpy")
        try:
            args = [df_x[v].values for v in var_names]
            y = f(*args)
            if np.isscalar(y):
                y = np.full(n_samples, y)
        except Exception as e:
            print(f"Error evaluating expression '{expressions[k]}': {e}")
            sys.exit(1)

        y = np.asarray(y)
        y_is_complex.append(np.iscomplexobj(y))
        y_blocks.append(y)

    # Column naming / formatting
    y_colnames = _make_y_column_names(y_prefix, len(exprs), complex_mode, y_is_complex)

    # Populate y columns in the same order as y_colnames
    col_i = 0
    for k, y in enumerate(y_blocks):
        want_split = (complex_mode == 'split') or (complex_mode == 'auto' and y_is_complex[k])

        if want_split:
            y_cols[y_colnames[col_i]] = np.real(y)
            y_cols[y_colnames[col_i + 1]] = np.imag(y)
            col_i += 2
        elif complex_mode == 'real':
            y_cols[y_colnames[col_i]] = np.real(y)
            col_i += 1
        elif complex_mode == 'imag':
            y_cols[y_colnames[col_i]] = np.imag(y)
            col_i += 1
        elif complex_mode == 'abs':
            y_cols[y_colnames[col_i]] = np.abs(y)
            col_i += 1
        elif complex_mode == 'angle':
            y_cols[y_colnames[col_i]] = np.angle(y)
            col_i += 1
        else:
            # real output (or forced unsplit)
            y_cols[y_colnames[col_i]] = y
            col_i += 1

    df_y = pd.DataFrame(y_cols)

    # Output dataframe: y first, then x
    df = pd.concat([df_y, df_x], axis=1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape}")
    print("Head:")
    print(df.head())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic dataset from (possibly complex) expression(s).")
    parser.add_argument("--expr", type=str, action='append', required=True,
                        help="Mathematical expression (SymPy). Can be specified multiple times for multi-output.")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path")
    parser.add_argument("--samples", type=int, default=10000, help="Number of samples")
    parser.add_argument("--min", type=float, default=1.0, help="Min feature value")
    parser.add_argument("--max", type=float, default=5.0, help="Max feature value")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--y-prefix", type=str, default='y', help="Prefix for target columns (default: 'y')")
    parser.add_argument("--complex", dest='complex_mode',
                        choices=['auto', 'split', 'real', 'imag', 'abs', 'angle'],
                        default='auto',
                        help="How to write complex outputs into CSV")

    args = parser.parse_args()

    generate_dataset(
        expressions=args.expr,
        output_path=args.output,
        n_samples=args.samples,
        x_min=args.min,
        x_max=args.max,
        seed=args.seed,
        y_prefix=args.y_prefix,
        complex_mode=args.complex_mode,
    )
