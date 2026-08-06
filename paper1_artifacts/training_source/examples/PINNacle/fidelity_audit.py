# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from official_assets import official_ref_path, official_repo_status

EXAMPLE_DIR = Path(__file__).resolve().parent
AUDIT_MD = EXAMPLE_DIR / "FIDELITY_AUDIT.md"
AUDIT_JSON = EXAMPLE_DIR / "fidelity_audit.json"


@dataclass(frozen=True)
class CaseAudit:
    case_name: str
    local_script: str
    official_class: str
    official_source: str
    fidelity_tier: str
    priority: int
    required_assets: tuple[str, ...]
    key_gaps: tuple[str, ...]
    next_action: str


CASES: tuple[CaseAudit, ...] = (
    CaseAudit(
        case_name="Burgers1d",
        local_script="burgers1d.py",
        official_class="Burgers1D",
        official_source="src/pde/burgers.py",
        fidelity_tier="exact",
        priority=2,
        required_assets=("burgers1d.dat",),
        key_gaps=(
            "The local script now uses the official [-1, 1] x [0, 1] Burgers domain.",
            "Boundary and initial conditions match the official zero-Dirichlet plus sin(-pi x) setup.",
            "Validation is performed directly against ref/burgers1d.dat at the official snapshot times.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="Burgers2d",
        local_script="burgers2d.py",
        official_class="Burgers2D",
        official_source="src/pde/burgers.py",
        fidelity_tier="surrogate",
        priority=8,
        required_assets=("burgers2d_0.dat", "burgers2d_init_u_0.dat", "burgers2d_init_v_0.dat"),
        key_gaps=(
            "Official case is the periodic [0, 4] x [0, 4] x [0, 1] benchmark with nu=0.001 and data-driven ICs.",
            "Current script uses a manufactured vector field instead of the official COMSOL reference solution and initial data.",
            "Periodic boundary handling should match the official x and y periodic constraints.",
        ),
        next_action="Load the official initial-condition tables and benchmark against ref/burgers2d_0.dat.",
    ),
    CaseAudit(
        case_name="Poisson2d-C",
        local_script="poisson2d_c.py",
        official_class="Poisson2D_Classic",
        official_source="src/pde/poisson.py",
        fidelity_tier="exact",
        priority=1,
        required_assets=("poisson1_cg_data.dat",),
        key_gaps=(
            "The local script now matches the official square-with-four-circles Laplace problem.",
            "Boundary supervision is split correctly between outer value 1 and inner value 0.",
            "Validation is performed on the official reference cloud from ref/poisson1_cg_data.dat.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="Poisson2d-CG",
        local_script="poisson2d_cg.py",
        official_class="PoissonBoltzmann2D",
        official_source="src/pde/poisson.py",
        fidelity_tier="surrogate",
        priority=4,
        required_assets=("poisson_boltzmann2d.dat",),
        key_gaps=(
            "Official benchmark uses the Poisson-Boltzmann PDE on a rectangle minus four circles, not an L-shaped Poisson domain.",
            "Boundary values are 0.2 on the outer rectangle and 1 on the circles.",
            "The source term and k^2 u reaction term are currently absent.",
        ),
        next_action="Rebuild this case around the official Poisson-Boltzmann geometry, forcing term, and boundary data.",
    ),
    CaseAudit(
        case_name="Poisson3d-CG",
        local_script="poisson3d_cg.py",
        official_class="Poisson3D_ComplexGeometry",
        official_source="src/pde/poisson.py",
        fidelity_tier="surrogate",
        priority=10,
        required_assets=("poisson_3d.dat",),
        key_gaps=(
            "Official geometry is a unit cube with four spherical cutouts and a z-interface, not a corner-cut cube.",
            "The PDE has piecewise mu and k parameters across the z-interface.",
            "The boundary condition is zero Neumann on the full complex boundary.",
        ),
        next_action="Implement the sphere-cut geometry plus piecewise coefficients and benchmark against ref/poisson_3d.dat.",
    ),
    CaseAudit(
        case_name="Poisson2d-MS",
        local_script="poisson2d_ms.py",
        official_class="Poisson2D_ManyArea",
        official_source="src/pde/poisson.py",
        fidelity_tier="surrogate",
        priority=6,
        required_assets=("poisson_manyarea.dat", "poisson_a_coef.dat", "poisson_f_coef.dat"),
        key_gaps=(
            "Official case uses a 5x5 piecewise coefficient field and blockwise multiscale source coefficients over [-10, 10]^2.",
            "Current script is a smooth manufactured multiscale sine problem on the unit square.",
            "The official boundary condition is Robin, not Dirichlet.",
        ),
        next_action="Load the official coefficient/source tables and switch the boundary condition to the official Robin form.",
    ),
    CaseAudit(
        case_name="Heat2d-VC",
        local_script="heat2d_vc.py",
        official_class="Heat2D_VaryingCoef",
        official_source="src/pde/heat.py",
        fidelity_tier="exact",
        priority=5,
        required_assets=("heat_darcy.dat", "heat_2d_coef_256.dat"),
        key_gaps=(
            "The local script now uses the official ref/heat_2d_coef_256.dat spatial diffusion field on [0, 1]^2 x [0, 5].",
            "The forcing term now matches the benchmark A=200 and m=(1, 5, 1) definition, with zero IC and Dirichlet boundary conditions.",
            "Validation is performed against the official ref/heat_darcy.dat COMSOL table.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="Heat2d-MS",
        local_script="heat2d_ms.py",
        official_class="Heat2D_Multiscale",
        official_source="src/pde/heat.py",
        fidelity_tier="exact",
        priority=3,
        required_assets=("heat_multiscale.dat",),
        key_gaps=(
            "The local script now uses the official anisotropic diffusion coefficients and time horizon [0, 5].",
            "Initial and boundary conditions now match the official sin(20 pi x) sin(pi y) plus homogeneous Dirichlet setup.",
            "Validation is performed against the official ref/heat_multiscale.dat COMSOL table.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="Heat2d-CG",
        local_script="heat2d_cg.py",
        official_class="Heat2D_ComplexGeometry",
        official_source="src/pde/heat.py",
        fidelity_tier="surrogate",
        priority=7,
        required_assets=("heat_complex.dat",),
        key_gaps=(
            "Official geometry is a large rectangle with 17 circular holes, not an L-shaped domain.",
            "Boundary conditions are Robin with three different target values depending on boundary subset.",
            "Current script does not reproduce the official geometry partition or Robin conditions.",
        ),
        next_action="Implement the official perforated geometry and the three Robin boundary subsets.",
    ),
    CaseAudit(
        case_name="Heat2d-LT",
        local_script="heat2d_lt.py",
        official_class="Heat2D_LongTime",
        official_source="src/pde/heat.py",
        fidelity_tier="surrogate",
        priority=11,
        required_assets=("heat_longtime.dat",),
        key_gaps=(
            "Official case runs to t=100 and includes a nonlinear forcing term depending on sin(k u^2) and time.",
            "The official initial condition is sin(4 pi x) sin(3 pi y) with zero Dirichlet boundary conditions.",
            "Current script is a manufactured decaying-mode heat problem instead of the benchmark long-time dynamics.",
        ),
        next_action="Replace the manufactured solution with the official nonlinear long-time forcing and ref/heat_longtime.dat evaluation.",
    ),
    CaseAudit(
        case_name="NS2d-C",
        local_script="ns2d_c.py",
        official_class="NS2D_LidDriven",
        official_source="src/pde/ns.py",
        fidelity_tier="surrogate",
        priority=9,
        required_assets=("lid_driven_a4.dat",),
        key_gaps=(
            "Official benchmark case is the steady lid-driven cavity, not a manufactured time-dependent flow.",
            "The top-wall velocity is a * x * (1 - x) with no-slip elsewhere and a single pressure anchor point.",
            "Current script uses a different PDE class, geometry, and evaluation setup.",
        ),
        next_action="Rebuild this script as the steady lid-driven cavity benchmark and validate against ref/lid_driven_a4.dat.",
    ),
    CaseAudit(
        case_name="NS2d-CG",
        local_script="ns2d_cg.py",
        official_class="NS2D_BackStep",
        official_source="src/pde/ns.py",
        fidelity_tier="surrogate",
        priority=12,
        required_assets=("ns_0_obstacle.dat",),
        key_gaps=(
            "Official complex-geometry case is the backward-facing-step domain with optional obstacles, not an L-shaped time-dependent flow.",
            "Boundary conditions are inflow velocity, outlet pressure, and no-slip elsewhere.",
            "Current script does not reproduce the official geometry or the steady-flow setup.",
        ),
        next_action="Implement the backward-facing-step geometry and benchmark against ref/ns_0_obstacle.dat.",
    ),
    CaseAudit(
        case_name="NS2d-LT",
        local_script="ns2d_lt.py",
        official_class="NS2D_LongTime",
        official_source="src/pde/ns.py",
        fidelity_tier="surrogate",
        priority=13,
        required_assets=("ns_long.dat",),
        key_gaps=(
            "Official case uses the channel domain [0, 2] x [0, 1] x [0, 5] with specified inflow forcing and zero initial state.",
            "The y-momentum equation includes the benchmark source term -sin(pi x) sin(pi y) sin(pi t).",
            "Current script is a manufactured long-time flow rather than the official forced Navier-Stokes problem.",
        ),
        next_action="Match the official forcing, boundary conditions, and zero initial state, then evaluate on ref/ns_long.dat.",
    ),
    CaseAudit(
        case_name="Wave1d-C",
        local_script="wave1d_c.py",
        official_class="Wave1D",
        official_source="src/pde/wave.py",
        fidelity_tier="exact",
        priority=14,
        required_assets=(),
        key_gaps=(
            "The local script now uses the official c=2 two-mode reference solution on [0, 1] x [0, 1].",
            "Boundary, displacement IC, and zero-velocity IC now all come from the official analytic benchmark definition.",
            "No external assets are required for this case; the exact benchmark is defined analytically.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="Wave2d-CG",
        local_script="wave2d_cg.py",
        official_class="Wave2D_Heterogeneous",
        official_source="src/pde/wave.py",
        fidelity_tier="surrogate",
        priority=15,
        required_assets=("wave_darcy.dat", "darcy_2d_coef_256.dat"),
        key_gaps=(
            "Official case is the heterogeneous-medium wave problem on [-1, 1]^2 x [0, 5], not an L-shaped wave domain.",
            "The PDE uses the provided Darcy-like coefficient field and zero Neumann spatial boundary conditions.",
            "The initial condition is a Gaussian bump with zero initial velocity.",
        ),
        next_action="Use the official coefficient field, Gaussian initial condition, and ref/wave_darcy.dat evaluation.",
    ),
    CaseAudit(
        case_name="Wave2d-MS",
        local_script="wave2d_ms.py",
        official_class="Wave2D_LongTime",
        official_source="src/pde/wave.py",
        fidelity_tier="surrogate",
        priority=16,
        required_assets=(),
        key_gaps=(
            "The official benchmark wave follow-up is the long-time anisotropic wave equation on [0, 1]^2 x [0, 100].",
            "Its reference solution uses mixed sin-sinh-cos modes, not the current manufactured multiscale field.",
            "Current script does not reproduce the long-time horizon or official boundary data.",
        ),
        next_action="Retarget this script to the official Wave2D_LongTime definition or rename it once the benchmark mapping is corrected.",
    ),
    CaseAudit(
        case_name="GS",
        local_script="gray_scott.py",
        official_class="GrayScottEquation",
        official_source="src/pde/chaotic.py",
        fidelity_tier="surrogate",
        priority=17,
        required_assets=("grayscott.dat",),
        key_gaps=(
            "Official Gray-Scott runs on [-1, 1]^2 x [0, 200] with epsilon=(1e-5, 5e-6), b=0.04, and d=0.1.",
            "The initial conditions are the two Gaussian-like bumps defined in the official source.",
            "Current script uses a short-horizon manufactured reaction-diffusion surrogate on the unit square.",
        ),
        next_action="Match the official domain, coefficients, and initial data, then evaluate on ref/grayscott.dat.",
    ),
    CaseAudit(
        case_name="KS",
        local_script="kuramoto_sivashinsky.py",
        official_class="KuramotoSivashinskyEquation",
        official_source="src/pde/chaotic.py",
        fidelity_tier="exact",
        priority=18,
        required_assets=("Kuramoto_Sivashinsky.dat",),
        key_gaps=(
            "The local script now uses the official [0, 2 pi] x [0, 1] domain and the benchmark alpha, beta, gamma coefficients.",
            "The initial condition now matches the official cos(x) * (1 + sin(x)) definition.",
            "Validation is now performed directly against ref/Kuramoto_Sivashinsky.dat over the full official x-t table.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="PNd",
        local_script="poisson_nd.py",
        official_class="PoissonND",
        official_source="src/pde/poisson.py",
        fidelity_tier="exact",
        priority=19,
        required_assets=(),
        key_gaps=(
            "The local script now uses the official sum-of-sines reference solution on the unit hypercube.",
            "The forcing term and boundary values now match the benchmark definition exactly.",
            "No external assets are required for this case; the exact benchmark is defined analytically.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="HNd",
        local_script="heat_nd.py",
        official_class="HeatND",
        official_source="src/pde/heat.py",
        fidelity_tier="exact",
        priority=20,
        required_assets=(),
        key_gaps=(
            "The local script now samples the official unit-ball interior and unit-sphere spatial boundary.",
            "The PDE, forcing term, initial condition, and spherical Neumann flux all match the official benchmark definition.",
            "No external assets are required for this case; the exact benchmark is defined analytically.",
        ),
        next_action="No definition-level fidelity work remains for this case; keep it in the unified harness and production benchmark runs.",
    ),
    CaseAudit(
        case_name="PInv",
        local_script="poisson_inverse.py",
        official_class="PoissonInv",
        official_source="src/pde/inverse.py",
        fidelity_tier="surrogate",
        priority=21,
        required_assets=(),
        key_gaps=(
            "Official inverse PDE is div(a grad u) + f = 0 with u=sin(pi x) sin(pi y) and a=1/(1 + x^2 + y^2 + (x-1)^2 + (y-1)^2).",
            "Observations are noisy u values on a fixed 50 x 50 grid, while a is constrained only on the boundary.",
            "Current script solves a different inverse PDE with different coefficient parameterization and boundary handling.",
        ),
        next_action="Rebuild the residual around the official div(a grad u) form and use the 50 x 50 noisy observation grid.",
    ),
    CaseAudit(
        case_name="HInv",
        local_script="heat_inverse.py",
        official_class="HeatInv",
        official_source="src/pde/inverse.py",
        fidelity_tier="surrogate",
        priority=22,
        required_assets=("heatinv_points.dat",),
        key_gaps=(
            "Official inverse case is on [-1, 1]^2 x [0, 1] with u_t - div(a grad u) - f = 0.",
            "Observation points come from ref/heatinv_points.dat and only the coefficient field a has boundary supervision.",
            "Current script adds state BC/IC terms that are not part of the official inverse benchmark.",
        ),
        next_action="Use ref/heatinv_points.dat and match the official inverse PDE and supervision layout exactly.",
    ),
)


def _tier_rank(tier: str) -> int:
    return {"exact": 0, "near_exact": 1, "surrogate": 2}[tier]


def _available_assets(required_assets: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(name for name in required_assets if official_ref_path(name) is not None)


def build_payload() -> dict[str, object]:
    repo_status = official_repo_status()
    records = []
    for case in sorted(CASES, key=lambda item: (item.priority, _tier_rank(item.fidelity_tier), item.case_name)):
        available_assets = _available_assets(case.required_assets)
        records.append(
            {
                **asdict(case),
                "available_assets": available_assets,
                "all_required_assets_available": len(available_assets) == len(case.required_assets),
            }
        )

    counts: dict[str, int] = {}
    for record in records:
        tier = str(record["fidelity_tier"])
        counts[tier] = counts.get(tier, 0) + 1

    return {
        "generated_from": str(Path(__file__).resolve()),
        "official_repo": repo_status,
        "summary": {
            "case_count": len(records),
            "fidelity_tiers": counts,
        },
        "cases": records,
    }


def _render_markdown(payload: dict[str, object]) -> str:
    summary = payload["summary"]
    repo_status = payload["official_repo"]
    cases = payload["cases"]
    official_root = repo_status["root"]
    lines: list[str] = []
    lines.append("# PINNacle Fidelity Audit")
    lines.append("")
    lines.append("This file is generated by `examples/PINNacle/fidelity_audit.py` and is meant to answer one question bluntly:")
    lines.append("")
    lines.append("> How close are the current local `examples/PINNacle` scripts to the official PINNacle benchmark definitions?")
    lines.append("")
    if official_root is None:
        lines.append("Official repo status: not found locally. Set `PINNACLE_OFFICIAL_ROOT` or clone the official repo to `/tmp/PINNacle_official`.")
    else:
        lines.append(f"Official repo status: found at `{official_root}`.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Cases audited: {summary['case_count']}")
    lines.append(f"- Exact: {summary['fidelity_tiers'].get('exact', 0)}")
    lines.append(f"- Near exact: {summary['fidelity_tiers'].get('near_exact', 0)}")
    lines.append(f"- Surrogate: {summary['fidelity_tiers'].get('surrogate', 0)}")
    lines.append("")
    lines.append("Interpretation:")
    lines.append("- `exact`: local script matches the official PDE, geometry, BC/IC layout, and evaluation setup.")
    lines.append("- `near_exact`: same benchmark family, but some official coefficients, domains, BCs, or reference-data hooks are still missing.")
    lines.append("- `surrogate`: current script is a benchmark-shaped starter, not the official benchmark definition.")
    lines.append("")
    lines.append("## Conversion Queue")
    lines.append("")
    lines.append("Priority order below is the recommended exactification sequence, not the current quality ranking.")
    lines.append("")
    lines.append("| Priority | Case | Local Script | Official Class | Tier | Assets |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for record in cases:
        if not record["required_assets"]:
            asset_status = "n/a"
        else:
            asset_status = "yes" if record["all_required_assets_available"] else "partial" if record["available_assets"] else "no"
        lines.append(
            f"| {record['priority']} | {record['case_name']} | `{record['local_script']}` | "
            f"`{record['official_class']}` | `{record['fidelity_tier']}` | {asset_status} |"
        )
    lines.append("")
    lines.append("## Case Notes")
    lines.append("")
    for record in cases:
        lines.append(f"### {record['case_name']}")
        lines.append("")
        lines.append(f"- Local script: `{record['local_script']}`")
        lines.append(f"- Official source: `{record['official_source']}::{record['official_class']}`")
        lines.append(f"- Current tier: `{record['fidelity_tier']}`")
        if record["required_assets"]:
            assets = ", ".join(f"`ref/{name}`" for name in record["required_assets"])
            lines.append(f"- Official assets: {assets}")
        else:
            lines.append("- Official assets: none required; this case is defined analytically in the benchmark repo.")
        for gap in record["key_gaps"]:
            lines.append(f"- Gap: {gap}")
        lines.append(f"- Next action: {record['next_action']}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    payload = build_payload()
    AUDIT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    AUDIT_MD.write_text(_render_markdown(payload), encoding="utf-8")
    print(f"[fidelity_audit] wrote {AUDIT_JSON}")
    print(f"[fidelity_audit] wrote {AUDIT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
