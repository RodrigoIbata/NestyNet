// SPDX-License-Identifier: MPL-2.0
// Copyright (c) 2023-2025 Rodrigo Ibata
// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
// This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#include <torch/extension.h>
#include <ATen/ATen.h>
#include <torch/autograd.h>
#include <cmath>
#include <limits>

// Template-based PCG solver that automatically adapts to tensor precision
template<typename scalar_t>
std::tuple<torch::Tensor,int64_t,scalar_t> pcg_solve_impl(
    const torch::Tensor& b,
    const torch::optional<torch::Tensor>& A,
    const torch::optional<py::object>& matvec_py,
    const torch::optional<py::object>& M_inv_py,
    const torch::optional<torch::Tensor>& x0,
    scalar_t rtol, scalar_t atol, int64_t minit, int64_t maxit) {

    torch::NoGradGuard no_grad;

    TORCH_CHECK(b.dim()==1, "b must be 1D");
    TORCH_CHECK(maxit > 0, "maxit must be > 0");
    const int64_t n = b.size(0);
    auto dev = b.device();
    auto dt  = b.dtype();

    // --- classify operator once
    enum class OpKind{Mat,Callable}; OpKind ok;
    py::object mv_call;
    if (A.has_value()) {
        ok = OpKind::Mat;
    } else {
        TORCH_CHECK(matvec_py.has_value() && !matvec_py->is_none(),
                    "Either A or matvec must be provided");
        mv_call = *matvec_py; ok = OpKind::Callable;
    }

    // --- classify preconditioner once (diag / dense / callable)
    enum class PrecKind{None,Diag,Dense,Callable}; PrecKind pk=PrecKind::None;
    torch::Tensor M_diag, M_dense;
    py::object   M_call;
    if (M_inv_py.has_value() && !M_inv_py->is_none()) {
        py::object obj = *M_inv_py;
        bool cast_ok = false;
        try { M_diag = obj.cast<torch::Tensor>(); cast_ok = true; }
        catch (const py::cast_error&) { cast_ok = false; }
        if (cast_ok) {
            TORCH_CHECK(M_diag.device()==dev, "M_inv device mismatch");
            TORCH_CHECK(M_diag.dtype()==dt,  "M_inv dtype mismatch");
            if (M_diag.dim()==1) {
                TORCH_CHECK(M_diag.size(0)==n, "M_inv 1D must have length n");
                pk=PrecKind::Diag;
            } else if (M_diag.dim()==2) {
                TORCH_CHECK(M_diag.size(0)==n && M_diag.size(1)==n,
                            "M_inv 2D must be (n,n)");
                M_dense = M_diag; // reuse storage name
                pk=PrecKind::Dense;
            } else {
                TORCH_CHECK(false, "M_inv tensor must be 1D (diag) or 2D (dense)");
            }
        } else {
            TORCH_CHECK(PyCallable_Check(obj.ptr()),
                        "M_inv must be a Tensor (1D/2D) or a callable");
            M_call = obj; pk=PrecKind::Callable;
        }
    }

    // --- preallocate buffers for explicit paths
    torch::Tensor mv_buf;
    if (ok==OpKind::Mat) mv_buf = torch::empty_like(b);
    torch::Tensor prec_buf;
    if (pk==PrecKind::Dense) prec_buf = torch::empty_like(b);

    // operator
    auto mv=[&](const torch::Tensor& v)->torch::Tensor{
        if (ok==OpKind::Mat) {
            // mv_buf = A @ v
            at::addmv_out(mv_buf, /*self=*/mv_buf, *A, v, /*beta=*/0, /*alpha=*/1);
            return mv_buf;
        } else {
            py::gil_scoped_acquire g;
            return mv_call(v).cast<torch::Tensor>();
        }
    };

    // preconditioner
    auto apply_prec=[&](const torch::Tensor& v)->torch::Tensor{
        switch(pk){
            case PrecKind::None:   return v;
            case PrecKind::Diag:   return M_diag * v;
            case PrecKind::Dense:  at::addmv_out(prec_buf, prec_buf, M_dense, v, 0, 1); return prec_buf;
            case PrecKind::Callable: { py::gil_scoped_acquire g; return M_call(v).cast<torch::Tensor>(); }
        }
        TORCH_CHECK(false,"bad precond"); return v;
    };

    // release GIL for pure-tensor path
    std::unique_ptr<py::gil_scoped_release> nogil;
    if (ok==OpKind::Mat && pk!=PrecKind::Callable) nogil = std::make_unique<py::gil_scoped_release>();

    // --- initialize x, r
    torch::Tensor x = x0.has_value()? x0->clone() : torch::zeros_like(b);
    torch::Tensor r;
    if (x0.has_value()) {
        if (ok==OpKind::Mat) {
            // r = b - A x0  (no extra temp)
            r = at::addmv(b, *A, *x0, /*beta=*/1, /*alpha=*/-1);
        } else {
            py::gil_scoped_acquire g;
            auto Ax0 = mv_call(*x0).cast<torch::Tensor>();
            r = b - Ax0;
        }
    } else {
        r = b.clone();
    }

    auto dot = [](const torch::Tensor& u, const torch::Tensor& v)->scalar_t {
        return at::dot(u,v).template item<scalar_t>();
    };

    const scalar_t b_norm   = std::sqrt(dot(b,b));
    const scalar_t eps      = std::numeric_limits<scalar_t>::epsilon();
    const scalar_t atol_eff = std::max(rtol*b_norm, atol);

    torch::Tensor z = apply_prec(r);
    torch::Tensor p = z.clone();

    scalar_t rz_old   = dot(r,z);
    scalar_t res_norm = std::sqrt(dot(r,r));

    if (minit<=0 && res_norm<atol_eff) return {x, int64_t(0), res_norm};

    // --- main loop
    int64_t it=0;
    for (; it<maxit; ++it) {
        torch::Tensor Ap = mv(p);
        const scalar_t pAp = dot(p,Ap);

        if (pAp < 0) {
            // true SD along z
            torch::Tensor Az = mv(z);
            const scalar_t zAz   = dot(z,Az);
            const scalar_t alpha = dot(r,z) / std::max(zAz, scalar_t(1e-30));
            x.add_(z,  alpha);
            r.add_(Az, -alpha);
            z = apply_prec(r);
            p.copy_(z);
            rz_old = dot(r,z);
        } else {
            const scalar_t p_norm  = std::sqrt(dot(p ,p ));
            const scalar_t Ap_norm = std::sqrt(dot(Ap,Ap));
            const scalar_t tol_num = scalar_t(10)*eps*p_norm*Ap_norm;

            if (pAp < tol_num) {
                // SD along z (avoid tiny pAp)
                torch::Tensor Az = mv(z);
                const scalar_t zAz   = dot(z,Az);
                const scalar_t alpha = dot(r,z) / std::max(zAz, scalar_t(1e-30));
                x.add_(z,  alpha);
                r.add_(Az, -alpha);
                z = apply_prec(r);
                p.copy_(z);
                rz_old = dot(r,z);
            } else {
                // standard CG step
                const scalar_t alpha = rz_old / pAp;
                x.add_(p,  alpha);
                r.add_(Ap, -alpha);
                z = apply_prec(r);
                const scalar_t rz_new   = dot(r,z);
                // Parity with the Python PCG: restart only on a genuine
                // relative collapse of r'z.  A previous absolute floor on
                // |rz_old| (units of ||r||^2 / M) compared against
                // eps*max(||b||,1) tripped routinely near convergence and
                // collapsed CG to preconditioned steepest descent.
                const bool restart      = std::abs(rz_new) < scalar_t(10)*eps*std::abs(rz_old);
                if (restart) {
                    p.copy_(z);
                } else {
                    const scalar_t beta = rz_new / rz_old;
                    p.mul_(beta).add_(z);  // p = beta*p + z
                }
                rz_old = rz_new;
            }
        }

        res_norm = std::sqrt(dot(r,r));
        if (it+1 >= minit && res_norm < atol_eff) break;
    }

    return {x, it+1, res_norm};
}

// Dispatcher that selects the right template based on tensor dtype
std::tuple<torch::Tensor, int64_t, double> pcg_solve_cpp(
    const torch::Tensor& b,
    const torch::optional<torch::Tensor>& A,
    const torch::optional<py::object>& matvec_py,
    const torch::optional<py::object>& M_inv_py,  // Can be tensor or callable
    const torch::optional<torch::Tensor>& x0,
    double rtol,
    double atol,
    int64_t minit,
    int64_t maxit
) {
    TORCH_CHECK(b.dim() == 1, "b must be 1-dimensional");
    TORCH_CHECK(b.is_contiguous(), "b must be contiguous");
    TORCH_CHECK(A.has_value() || (matvec_py.has_value() && !matvec_py->is_none()),
                "Either A or matvec must be provided");

    const int64_t n = b.size(0);

    // Validate inputs
    if (A.has_value()) {
        TORCH_CHECK(A->dim() == 2, "A must be 2-dimensional");
        TORCH_CHECK(A->size(0) == n && A->size(1) == n, "A must be (n, n)");
        TORCH_CHECK(A->is_contiguous(), "A must be contiguous");
        TORCH_CHECK(A->dtype() == b.dtype(), "A and b must have same dtype");
    }
    if (x0.has_value()) {
        TORCH_CHECK(x0->dim() == 1 && x0->size(0) == n, "x0 must have size n");
        TORCH_CHECK(x0->dtype() == b.dtype(), "x0 and b must have same dtype");
    }

    torch::Tensor x; int64_t its; double res_norm_ret;

    if (b.dtype() == torch::kFloat64) {
        auto result = pcg_solve_impl<double>(b, A, matvec_py, M_inv_py, x0, rtol, atol, minit, maxit);
        x = std::get<0>(result); its = std::get<1>(result); res_norm_ret = std::get<2>(result);
    } else if (b.dtype() == torch::kFloat32) {
        auto result = pcg_solve_impl<float>(b, A, matvec_py, M_inv_py, x0,
                                            static_cast<float>(rtol), static_cast<float>(atol),
                                            minit, maxit);
        x = std::get<0>(result); its = std::get<1>(result); res_norm_ret = static_cast<double>(std::get<2>(result));
    } else if (b.dtype()==torch::kFloat16) {
        auto b_fp32  = b.to(torch::kFloat32);
        auto A_fp32  = A.has_value()? torch::optional<torch::Tensor>(A->to(torch::kFloat32)) : torch::nullopt;
        auto x0_fp32 = x0.has_value()? torch::optional<torch::Tensor>(x0->to(torch::kFloat32)) : torch::nullopt;

        torch::optional<py::object> M_inv32 = torch::nullopt;
        if (M_inv_py.has_value() && !M_inv_py->is_none()) {
            if (py::isinstance<torch::Tensor>(*M_inv_py)) {
                auto t = M_inv_py->cast<torch::Tensor>().to(torch::kFloat32);
                M_inv32 = py::cast(t);
            } else { M_inv32 = *M_inv_py; }
        }

        auto result = pcg_solve_impl<float>(b_fp32, A_fp32, matvec_py, M_inv32, x0_fp32,
                                            float(rtol), float(atol), minit, maxit);
        x = std::get<0>(result).to(torch::kFloat16);
        its = std::get<1>(result);
        res_norm_ret = static_cast<double>(std::get<2>(result));
    } else {
        TORCH_CHECK(false, "Unsupported dtype. Only float16, float32, and float64 are supported.");
    }

    return std::make_tuple(x, its, res_norm_ret);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pcg_solve_cpp", &pcg_solve_cpp, "Preconditioned Conjugate Gradient solver (C++)",
          py::arg("b"),
          py::arg("A") = py::none(),
          py::arg("matvec") = py::none(),
          py::arg("M_inv") = py::none(),  // Tensor (diag/dense) or callable
          py::arg("x0") = py::none(),
          py::arg("rtol") = 1e-10,
          py::arg("atol") = 0.0,
          py::arg("minit") = 3,
          py::arg("maxit") = 1000);
}