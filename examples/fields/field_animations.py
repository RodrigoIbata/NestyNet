#!/usr/bin/env python
# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Generates animated field visualizations from random NestyNet models.
The animations show smooth, evolving 2D scalar and vector fields
produced by segmented neural networks with smoothly-varying parameters.

Usage:
    python field_animations.py                # Show animation live
    python field_animations.py --save         # Save as MP4
    python field_animations.py --style curl   # Choose style: landscape, curl, interference, wave
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation

import nestynet
from nestynet.default_setup import dtype, initialize_environment


def make_grid(N=256, lo=-2.0, hi=2.0, device='cpu'):
    """Create a flat (N*N, 2) grid of evaluation points."""
    lin = torch.linspace(lo, hi, N, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(lin, lin, indexing='ij')
    grid = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=1)
    return grid, N


def build_model(Nout, segments, device, seed=0, model_type='G_Model', scale=0.3):
    """Build a random model."""
    initialize_environment(seed)
    model = nestynet.nets.NestyNet_Model(
        model_type, Nout_size=Nout, Nx_size=2, num_segments=segments,
        model_scale=scale, dtype=dtype, device=device
    )
    return model


def smooth_parameter_drift(model, t, base_params, drift_vecs, speed=0.4):
    """Smoothly oscillate model parameters around their base values."""
    with torch.no_grad():
        for p, bp, dv in zip(model.parameters(), base_params, drift_vecs):
            p.copy_(bp + dv * np.sin(speed * t))


# ──────────────────────────── Animation styles ────────────────────────────

def animate_landscape(args):
    """Smooth evolving scalar field shown as a coloured surface."""
    device = 'cpu'
    grid, N = make_grid(N=args.res, device=device)
    model = build_model(Nout=1, segments=48, device=device, seed=args.seed)

    base_params = [p.data.clone() for p in model.parameters()]
    drift_vecs = [0.6 * torch.randn_like(p) for p in model.parameters()]

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()

    with torch.no_grad():
        z0 = model(grid).reshape(N, N).cpu().numpy()
    im = ax.imshow(z0, cmap='twilight_shifted', origin='lower',
                   extent=[-2, 2, -2, 2], interpolation='bilinear')

    def update(frame):
        smooth_parameter_drift(model, frame, base_params, drift_vecs, speed=0.25)
        with torch.no_grad():
            z = model(grid).reshape(N, N).cpu().numpy()
        im.set_data(z)
        im.set_clim(z.min(), z.max())
        return [im]

    ani = FuncAnimation(fig, update, frames=args.frames, interval=50, blit=True)
    return fig, ani


def animate_curl(args):
    """Animated curl/vorticity field from a 2-output model using analytic derivatives."""
    device = 'cpu'
    grid, N = make_grid(N=args.res, device=device)
    model = build_model(Nout=2, segments=48, device=device, seed=args.seed)

    base_params = [p.data.clone() for p in model.parameters()]
    drift_vecs = [0.5 * torch.randn_like(p) for p in model.parameters()]

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()

    # Initial
    curl = _compute_curl(model, grid, N)
    im = ax.imshow(curl, cmap='RdBu_r', origin='lower',
                   extent=[-2, 2, -2, 2], interpolation='bilinear')

    def update(frame):
        smooth_parameter_drift(model, frame, base_params, drift_vecs, speed=0.2)
        c = _compute_curl(model, grid, N)
        im.set_data(c)
        vmax = max(abs(c.min()), abs(c.max())) + 1e-8
        im.set_clim(-vmax, vmax)
        return [im]

    ani = FuncAnimation(fig, update, frames=args.frames, interval=50, blit=True)
    return fig, ani


def _compute_curl(model, grid, N):
    """Compute curl (dF2/dx - dF1/dy) using NestyNet's analytic Jacobian."""
    with torch.no_grad():
        J = model.base_model.grad(grid)  # [B, O=2, Nx=2]: Jacobian ∂F_o/∂x_n
    # curl_z = ∂F2/∂x - ∂F1/∂y
    curl = (J[:, 1, 0] - J[:, 0, 1]).reshape(N, N).cpu().numpy()
    return curl


def animate_interference(args):
    """Interference pattern from multiple outputs superposed."""
    device = 'cpu'
    grid, N = make_grid(N=args.res, device=device)
    model = build_model(Nout=3, segments=96, device=device, seed=args.seed,
                        model_type='G_Model', scale=2.0)

    base_params = [p.data.clone() for p in model.parameters()]
    drift_vecs = [0.4 * torch.randn_like(p) for p in model.parameters()]

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()

    with torch.no_grad():
        f = model(grid)  # (N*N, 3)
    rgb = _to_rgb(f, N)
    im = ax.imshow(rgb, origin='lower', extent=[-2, 2, -2, 2], interpolation='bilinear')

    def update(frame):
        smooth_parameter_drift(model, frame, base_params, drift_vecs, speed=0.08)
        with torch.no_grad():
            f = model(grid)
        rgb = _to_rgb(f, N)
        im.set_data(rgb)
        return [im]

    ani = FuncAnimation(fig, update, frames=args.frames, interval=50, blit=True)
    return fig, ani


def _to_rgb(f, N):
    """Map 3-output model to RGB via sinusoidal interference fringes."""
    arr = f.cpu().numpy().reshape(N, N, 3)
    # Apply sin with different frequencies per channel to create fringes
    freqs = np.array([3.0, 4.0, 5.0])
    arr = 0.5 + 0.5 * np.sin(arr * freqs[None, None, :])
    return arr.clip(0, 1)


def animate_wave(args):
    """Gradient-magnitude field giving a wave/ripple look, using analytic derivatives."""
    device = 'cpu'
    grid, N = make_grid(N=args.res, device=device)
    model = build_model(Nout=1, segments=48, device=device, seed=args.seed)

    base_params = [p.data.clone() for p in model.parameters()]
    drift_vecs = [0.5 * torch.randn_like(p) for p in model.parameters()]

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set_axis_off()

    z0 = _grad_magnitude(model, grid, N)
    im = ax.imshow(z0, cmap='inferno', origin='lower',
                   extent=[-2, 2, -2, 2], interpolation='bilinear')

    def update(frame):
        smooth_parameter_drift(model, frame, base_params, drift_vecs, speed=0.2)
        z = _grad_magnitude(model, grid, N)
        im.set_data(z)
        im.set_clim(z.min(), z.max())
        return [im]

    ani = FuncAnimation(fig, update, frames=args.frames, interval=50, blit=True)
    return fig, ani


def _grad_magnitude(model, grid, N):
    """Compute log(1 + |grad f|^2) using NestyNet's analytic Jacobian."""
    with torch.no_grad():
        J = model.base_model.grad(grid)  # [B, O=1, Nx=2]
        grad_f = J[:, 0, :]  # [B, 2]: (∂f/∂x, ∂f/∂y)
    mag_sq = (grad_f ** 2).sum(dim=1).reshape(N, N).cpu().numpy()
    return np.log1p(mag_sq)


# ──────────────────────────── Main ────────────────────────────

STYLES = {
    'landscape': animate_landscape,
    'curl': animate_curl,
    'interference': animate_interference,
    'wave': animate_wave,
}

def main():
    parser = argparse.ArgumentParser(description='NestyNet field animations')
    parser.add_argument('--style', choices=STYLES.keys(), default='interference',
                        help='Animation style')
    parser.add_argument('--save', action='store_true', help='Save as MP4 instead of displaying')
    parser.add_argument('--filename', default=None, help='Output filename (default: field_<style>.mp4)')
    parser.add_argument('--frames', type=int, default=300, help='Number of frames')
    parser.add_argument('--res', type=int, default=256, help='Grid resolution (NxN)')
    parser.add_argument('--seed', type=int, default=7, help='Random seed')
    parser.add_argument('--all', action='store_true', help='Generate all styles')
    args = parser.parse_args()

    styles_to_run = STYLES.keys() if args.all else [args.style]

    for style in styles_to_run:
        print(f"Generating '{style}' animation...")
        fig, ani = STYLES[style](args)

        if args.save or args.all:
            fname = args.filename or f'field_{style}.mp4'
            ani.save(fname, writer='ffmpeg', fps=30, dpi=150)
            print(f"  Saved to {fname}")
            plt.close(fig)
        else:
            plt.show()
            break  # only show one interactively


if __name__ == '__main__':
    main()
