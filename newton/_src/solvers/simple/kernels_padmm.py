# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Warp/block-per-world Delassus assembly, Cholesky factorization, and Proximal-ADMM (PADMM)
NCP solver kernels for :class:`~newton.solvers.SolverSimple`.

Implements Simple's preconditioned Proximal-ADMM algorithm (Carpentier et al.,
RSS 2024) in two specialized low-register-pressure kernels:
1. ``make_assemble_precond_cholesky_kernel``: active-size Delassus assembly
   ``G = W W^T + diag(compliance)`` (using coalesced transposed ``W`` and
   ``row_min_dof`` sparsity), block-isotropic preconditioning, warm-start scaling,
   Cholesky factorization of ``A = D + (eta + rho) * I``, and—on the CUDA
   single-warp fast path for ``m <= 128``—in-place symmetric inversion
   ``A^{-1} = L^{-T} L^{-1}``.
2. ``make_solve_padmm_loop_kernel``: Nesterov-accelerated PADMM iteration loop.
   For ``m <= 128`` on CUDA warps, each iteration evaluates ``x = A^{-1} rhs`` via
   a 100%-parallel, zero-dependency coalesced GEMV (avoiding the ``2 * m`` serial
   warp dependencies of triangular solves) in a zero-spill native warp loop.
   Larger systems (``m > 128``), adaptive-penalty refactors, and CPU execution
   use the exact coalesced packed-Cholesky triangular solver.
"""

from __future__ import annotations

import functools

import warp as wp

from .types import (
    FLOAT32_EPS,
    FLOAT32_MAX,
    SimplePADMMConfigStruct,
    SimplePADMMStatus,
)

__all__ = [
    "PADMM_WORK_SLOTS",
    "make_assemble_precond_cholesky_kernel",
    "make_solve_padmm_loop_kernel",
    "project_to_coulomb_cone",
    "write_world_residual",
]

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_CHOLESKY_MIN_PIVOT = wp.constant(wp.float32(1.0e-12))
_PRECOND_MIN = wp.constant(wp.float32(1.0 / 50.0))
_PRECOND_MAX = wp.constant(wp.float32(50.0))

# Packed workspace slot indices in work[w, slot, i]
_WK_P = wp.constant(wp.int32(0))
_WK_VF = wp.constant(wp.int32(1))
_WK_LB = wp.constant(wp.int32(2))
_WK_UB = wp.constant(wp.int32(3))
_WK_RHS = wp.constant(wp.int32(4))
_WK_U = wp.constant(wp.int32(5))
_WK_X = wp.constant(wp.int32(6))
_WK_Y = wp.constant(wp.int32(7))
_WK_Z = wp.constant(wp.int32(8))
_WK_XP = wp.constant(wp.int32(9))
_WK_YP = wp.constant(wp.int32(10))
_WK_ZP = wp.constant(wp.int32(11))
_WK_Y_HAT = wp.constant(wp.int32(12))
_WK_Z_HAT = wp.constant(wp.int32(13))
_WK_DXP = wp.constant(wp.int32(14))
PADMM_WORK_SLOTS = 15


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    __syncthreads();
    #endif
    """
)
def _block_sync(): ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    __syncwarp();
    #endif
    """
)
def _warp_sync(): ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    float r = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        r += __shfl_xor_sync(0xffffffffu, r, o, 32);
    return r;
    #else
    return v;
    #endif
    """
)
def _warp_reduce_sum(v: wp.float32) -> wp.float32: ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    float r = v;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        r = fmaxf(r, __shfl_xor_sync(0xffffffffu, r, o, 32));
    return r;
    #else
    return v;
    #endif
    """
)
def _warp_reduce_max(v: wp.float32) -> wp.float32: ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, v, 0, 32);
    #else
    return v;
    #endif
    """
)
def _warp_broadcast_f32(v: wp.float32) -> wp.float32: ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    return __shfl_sync(0xffffffffu, v, 0, 32);
    #else
    return v;
    #endif
    """
)
def _warp_broadcast_i32(v: wp.int32) -> wp.int32: ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    // Fused single-warp Delassus assembly + preconditioning + Cholesky + in-place A_inv
    // for single-articulation worlds with m <= 128. Operates purely in L_mat (zero G_col traffic).
    __shared__ float s_col[128];

    const int* __restrict__ a1 = row_art1.data + (size_t)w * (row_art1.strides[0] / sizeof(int));
    const int* __restrict__ md1 = row_min_dof1.data + (size_t)w * (row_min_dof1.strides[0] / sizeof(int));
    const int* __restrict__ dof_cnt = art_dof_count.data;
    const float* __restrict__ W1p = row_W1.data + (size_t)w * max_art_dofs * max_rows;
    const float* __restrict__ comp = row_compliance.data + (size_t)w * (row_compliance.strides[0] / sizeof(float));
    const float* __restrict__ mu_p = con_mu.data + (size_t)w * (con_mu.strides[0] / sizeof(float));
    const float* __restrict__ vf_in = row_vf.data + (size_t)w * (row_vf.strides[0] / sizeof(float));
    const float* __restrict__ lb_in = bound_lower.data + (size_t)w * (bound_lower.strides[0] / sizeof(float));
    const float* __restrict__ ub_in = bound_upper.data + (size_t)w * (bound_upper.strides[0] / sizeof(float));
    const float* __restrict__ ilam = init_lam.data + (size_t)w * (init_lam.strides[0] / sizeof(float));
    const float* __restrict__ ivel = init_vel.data + (size_t)w * (init_vel.strides[0] / sizeof(float));

    float* __restrict__ M = L_mat.data + (size_t)w * (L_mat.strides[0] / sizeof(float));
    const size_t w_stride = work.strides[0] / sizeof(float);
    const size_t s_stride = work.strides[1] / sizeof(float);
    float* __restrict__ W = work.data + (size_t)w * w_stride;
    float* __restrict__ wP    = W + 0  * s_stride;
    float* __restrict__ wVF   = W + 1  * s_stride;
    float* __restrict__ wLB   = W + 2  * s_stride;
    float* __restrict__ wUB   = W + 3  * s_stride;
    float* __restrict__ wX    = W + 6  * s_stride;
    float* __restrict__ wY    = W + 7  * s_stride;
    float* __restrict__ wZ    = W + 8  * s_stride;
    float* __restrict__ wXP   = W + 9  * s_stride;
    float* __restrict__ wYP   = W + 10 * s_stride;
    float* __restrict__ wZP   = W + 11 * s_stride;
    float* __restrict__ w_y_hat = W + 12 * s_stride;
    float* __restrict__ w_z_hat = W + 13 * s_stride;
    float* __restrict__ wDXP  = W + 14 * s_stride;

    const int ccgo = n_bnd + n_lim;

    // 0. Assemble Delassus lower triangle directly into M
    for (int col = 0; col < m; ++col) {
        int a1_j = a1[col];
        int min1_j = md1[col];
        int n_d = (a1_j >= 0) ? dof_cnt[a1_j] : 0;
        if (n_d <= 128) {
            for (int k = min1_j + tid; k < n_d; k += 32) {
                s_col[k] = __ldg(W1p + (size_t)k * max_rows + col);
            }
            __syncwarp();
        }
        int col_off = col * m;
        for (int row = col + tid; row < m; row += 32) {
            float acc = 0.0f;
            if (a1_j >= 0 && a1[row] == a1_j) {
                int k0 = max(md1[row], min1_j);
                if (n_d <= 128) {
                    for (int k = k0; k < n_d; ++k) {
                        acc = fmaf(__ldg(W1p + (size_t)k * max_rows + row), s_col[k], acc);
                    }
                } else {
                    for (int k = k0; k < n_d; ++k) {
                        const float* Wk = W1p + (size_t)k * max_rows;
                        acc = fmaf(__ldg(Wk + row), __ldg(Wk + col), acc);
                    }
                }
            }
            if (row == col) {
                acc += comp[row];
            }
            M[col_off + row] = acc;
        }
        __syncwarp();
    }

    // 1. Diagonal block-isotropic preconditioner P (also cached in s_col)
    if (cfg.preconditioning != 0) {
        for (int i = tid; i < ccgo; i += 32) {
            float p = fminf(fmaxf(rsqrtf(fabsf(M[i * m + i]) + 1.1920929e-7f), 0.02f), 50.0f);
            wP[i] = p;
            s_col[i] = p;
        }
        for (int c = tid; c < n_con; c += 32) {
            int r0 = ccgo + 3 * c;
            float d0 = M[r0 * m + r0];
            float d1 = M[(r0 + 1) * m + (r0 + 1)];
            float d2 = M[(r0 + 2) * m + (r0 + 2)];
            float p = fminf(fmaxf(rsqrtf(fabsf(fmaxf(d0, fmaxf(d1, d2))) + 1.1920929e-7f), 0.02f), 50.0f);
            wP[r0 + 0] = p; wP[r0 + 1] = p; wP[r0 + 2] = p;
            s_col[r0 + 0] = p; s_col[r0 + 1] = p; s_col[r0 + 2] = p;
        }
    } else {
        for (int i = tid; i < m; i += 32) {
            wP[i] = 1.0f;
            s_col[i] = 1.0f;
        }
    }
    __syncwarp();

    // 2. Precondition M in place + add sigma*I, scale vectors and warmstarts
    const float sigma = cfg.eta + cfg.rho_0;
    for (int col = 0; col < m; ++col) {
        float p_col = s_col[col];
        int col_off = col * m;
        for (int row = col + tid; row < m; row += 32) {
            float val = M[col_off + row];
            if (cfg.preconditioning != 0) {
                val *= s_col[row] * p_col;
            }
            if (row == col) {
                val += sigma;
            }
            M[col_off + row] = val;
        }
    }
    for (int i = tid; i < m; i += 32) {
        float pi = s_col[i];
        float inv_pi = 1.0f / pi;
        wVF[i] = vf_in[i] * pi;
        if (i < n_bnd) {
            wLB[i] = lb_in[i] * inv_pi;
            wUB[i] = ub_in[i] * inv_pi;
        }
        float x0 = ilam[i] * inv_pi;
        float z0 = ivel[i] * pi;
        wXP[i] = x0; wYP[i] = x0; w_y_hat[i] = x0; wX[i] = x0; wY[i] = x0;
        wZP[i] = z0; w_z_hat[i] = z0; wZ[i] = z0;
        wDXP[i] = 0.0f;
    }
    __syncwarp();

    for (int c = tid; c < n_con; c += 32) {
        int r0 = ccgo + 3 * c;
        float vtx = w_z_hat[r0 + 0];
        float vty = w_z_hat[r0 + 1];
        float ds = mu_p[c] * sqrtf(vtx * vtx + vty * vty);
        w_z_hat[r0 + 2] += ds;
        wZP[r0 + 2] += ds;
    }

    // 3. In-place Cholesky factorization into packed M (lower=L_col, diag=1/L_jj, upper=L_row)
    for (int j = 0; j < m; ++j) {
        int j_off = j * m;
        for (int k = tid; k < j; k += 32) {
            s_col[k] = M[j_off + k];
        }
        __syncwarp();
        float s_diag = 0.0f;
        for (int i = j + tid; i < m; i += 32) {
            float s = M[j_off + i];
            for (int k = 0; k < j; ++k) {
                s = fmaf(-M[k * m + i], s_col[k], s);
            }
            M[j_off + i] = s;
            if (i == j) s_diag = s;
        }
        float inv_d = 0.0f;
        if (tid == 0) {
            inv_d = rsqrtf(fmaxf(s_diag, 1.0e-12f));
            M[j_off + j] = inv_d;
        }
        inv_d = __shfl_sync(0xffffffffu, inv_d, 0, 32);
        for (int i = j + 1 + tid; i < m; i += 32) {
            float val = M[j_off + i] * inv_d;
            M[j_off + i] = val;
            M[i * m + j] = val;
        }
        __syncwarp();
    }

    // 4. Phase 1: Lower-triangular inversion L -> L_inv (in place)
    for (int j = m - 1; j >= 0; --j) {
        int j_off = j * m;
        float inv_dj = M[j_off + j];
        for (int i = j + 1 + tid; i < m; i += 32) {
            s_col[i] = M[j_off + i];
        }
        __syncwarp();
        for (int i = j + 1 + tid; i < m; i += 32) {
            float acc = 0.0f;
            for (int k = j + 1; k <= i; ++k) {
                acc = fmaf(M[k * m + i], s_col[k], acc);
            }
            float val = -inv_dj * acc;
            M[j_off + i] = val;
            M[i * m + j] = val;
        }
        __syncwarp();
    }

    // 5. Phase 2: Symmetric product A_inv = L_inv^T * L_inv into upper triangle
    for (int j = 0; j < m; ++j) {
        int j_off = j * m;
        for (int k = j + tid; k < m; k += 32) {
            s_col[k] = M[j_off + k];
        }
        __syncwarp();
        for (int i = tid; i <= j; i += 32) {
            float acc = 0.0f;
            for (int k = j; k < m; ++k) {
                acc = fmaf(M[k * m + i], s_col[k], acc);
            }
            M[j_off + i] = acc;
        }
        __syncwarp();
    }

    // 6. Phase 3: Mirror upper triangle to lower triangle for coalesced GEMV
    for (int j = 0; j < m; ++j) {
        int j_off = j * m;
        for (int i = j + 1 + tid; i < m; i += 32) {
            M[j_off + i] = M[i * m + j];
        }
    }
    __syncwarp();
    #endif
    """
)
def _assemble_precond_cholesky_ainv_warp(
    w: wp.int32,
    tid: wp.int32,
    m: wp.int32,
    n_bnd: wp.int32,
    n_lim: wp.int32,
    n_con: wp.int32,
    max_rows: wp.int32,
    max_art_dofs: wp.int32,
    cfg: SimplePADMMConfigStruct,
    art_dof_count: wp.array[wp.int32],
    row_art1: wp.array2d[wp.int32],
    row_min_dof1: wp.array2d[wp.int32],
    row_W1: wp.array[wp.float32],
    row_compliance: wp.array2d[wp.float32],
    con_mu: wp.array2d[wp.float32],
    row_vf: wp.array2d[wp.float32],
    bound_lower: wp.array2d[wp.float32],
    bound_upper: wp.array2d[wp.float32],
    init_lam: wp.array2d[wp.float32],
    init_vel: wp.array2d[wp.float32],
    L_mat: wp.array2d[wp.float32],
    work: wp.array3d[wp.float32],
): ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    // In-place inversion of packed Cholesky L_mat -> full symmetric A_inv = L^{-T} L^{-1}
    // for m <= 128 using a single warp (32 lanes) and 512 bytes of shared memory.
    __shared__ float s_col[128];
    float* __restrict__ M = L_mat.data + (size_t)w * (L_mat.strides[0] / sizeof(float));

    // Phase 1: Lower-triangular inversion L -> L_inv (stored in both lower & upper triangles)
    for (int j = m - 1; j >= 0; --j) {
        int j_off = j * m;
        float inv_dj = M[j_off + j];
        for (int i = j + 1 + tid; i < m; i += 32) {
            s_col[i] = M[j_off + i];
        }
        __syncwarp();
        for (int i = j + 1 + tid; i < m; i += 32) {
            float acc = 0.0f;
            for (int k = j + 1; k <= i; ++k) {
                acc = fmaf(M[k * m + i], s_col[k], acc);
            }
            float val = -inv_dj * acc;
            M[j_off + i] = val;
            M[i * m + j] = val;
        }
        __syncwarp();
    }

    // Phase 2: Symmetric product A_inv = L_inv^T * L_inv into upper triangle M[j * m + i] (i <= j)
    for (int j = 0; j < m; ++j) {
        int j_off = j * m;
        for (int k = j + tid; k < m; k += 32) {
            s_col[k] = M[j_off + k];
        }
        __syncwarp();
        for (int i = tid; i <= j; i += 32) {
            float acc = 0.0f;
            for (int k = j; k < m; ++k) {
                acc = fmaf(M[k * m + i], s_col[k], acc);
            }
            M[j_off + i] = acc;
        }
        __syncwarp();
    }

    // Phase 3: Mirror upper triangle to lower triangle so every column of A_inv is contiguous
    for (int j = 0; j < m; ++j) {
        int j_off = j * m;
        for (int i = j + 1 + tid; i < m; i += 32) {
            M[j_off + i] = M[i * m + j];
        }
    }
    __syncwarp();
    #endif
    """
)
def _invert_cholesky_to_ainv_warp(
    w: wp.int32,
    tid: wp.int32,
    m: wp.int32,
    L_mat: wp.array2d[wp.float32],
): ...


@wp.func_native(
    """
    #if defined(__CUDA_ARCH__)
    // Zero-spill single-warp Nesterov-accelerated PADMM loop for m <= 128 using explicit A_inv.
    __shared__ float s_rhs[128];

    const float* __restrict__ A = A_inv.data + (size_t)w * (A_inv.strides[0] / sizeof(float));
    const float* __restrict__ mu_p = con_mu.data + (size_t)w * (con_mu.strides[0] / sizeof(float));
    const size_t w_stride = work.strides[0] / sizeof(float);
    const size_t s_stride = work.strides[1] / sizeof(float);
    float* __restrict__ W = work.data + (size_t)w * w_stride;

    float* __restrict__ wP    = W + 0  * s_stride;
    float* __restrict__ wVF   = W + 1  * s_stride;
    float* __restrict__ wLB   = W + 2  * s_stride;
    float* __restrict__ wUB   = W + 3  * s_stride;
    float* __restrict__ wX    = W + 6  * s_stride;
    float* __restrict__ wY    = W + 7  * s_stride;
    float* __restrict__ wZ    = W + 8  * s_stride;
    float* __restrict__ wXP   = W + 9  * s_stride;
    float* __restrict__ wYP   = W + 10 * s_stride;
    float* __restrict__ wZP   = W + 11 * s_stride;
    float* __restrict__ w_y_hat = W + 12 * s_stride;
    float* __restrict__ w_z_hat = W + 13 * s_stride;
    float* __restrict__ wDXP  = W + 14 * s_stride;

    const int i0 = tid;
    const int i1 = tid + 32;
    const int i2 = tid + 64;
    const int i3 = tid + 96;
    const int ccgo = n_bnd + n_lim;

    const float eta = cfg.eta;
    const float rho = cfg.rho_0;
    const float inv_rho = 1.0f / rho;
    const float sigma = eta + rho;
    const float primal_tol = cfg.primal_tolerance;
    const float dual_tol = cfg.dual_tolerance;
    const float rel_tol = cfg.contact_primal_relative_tolerance;
    const float restart_tol = cfg.restart_tolerance;
    const int use_accel = cfg.use_acceleration;
    const int max_iters = cfg.max_iterations;

    float a_p = cfg.a_0;
    float r_a_p = 3.402823466e+38f;
    int converged = 0;
    int iters_done = 0;
    float r_p_final = 0.0f;
    float r_d_final = 0.0f;
    int num_restarts = 0;

    for (int it = 0; it < max_iters; ++it) {
        // 1. De Saxce correction + RHS stored directly in shared memory s_rhs[0..m-1]
        for (int i = tid; i < m; i += 32) {
            float s_i = 0.0f;
            if (i >= ccgo) {
                int c_off = i - ccgo;
                int cid = c_off / 3;
                if (c_off - 3 * cid == 2) {
                    int r0 = ccgo + 3 * cid;
                    float vtx = w_z_hat[r0 + 0];
                    float vty = w_z_hat[r0 + 1];
                    s_i = mu_p[cid] * sqrtf(vtx * vtx + vty * vty);
                }
            }
            s_rhs[i] = -wVF[i] - s_i + eta * wXP[i] + rho * w_y_hat[i] + w_z_hat[i];
        }
        __syncwarp();

        // 2. Pipelined coalesced GEMV: x = A_inv * s_rhs (zero serial dependencies!)
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        for (int j = 0; j < m; ++j) {
            float rj = s_rhs[j];
            const float* col = A + j * m;
            if (i0 < m) x0 = fmaf(__ldg(col + i0), rj, x0);
            if (i1 < m) x1 = fmaf(__ldg(col + i1), rj, x1);
            if (i2 < m) x2 = fmaf(__ldg(col + i2), rj, x2);
            if (i3 < m) x3 = fmaf(__ldg(col + i3), rj, x3);
        }
        if (i0 < m) wX[i0] = x0;
        if (i1 < m) wX[i1] = x1;
        if (i2 < m) wX[i2] = x2;
        if (i3 < m) wX[i3] = x3;
        __syncwarp();

        // 3. Projection (y), dual update (z), and residual evaluation
        float r_p_loc = 0.0f;
        float r_d_loc = 0.0f;
        float r_dy_sq_loc = 0.0f;
        float r_dz_sq_loc = 0.0f;

        for (int i = tid; i < ccgo; i += 32) {
            float xi = wX[i];
            float xp = wXP[i];
            float yh = w_y_hat[i];
            float zh = w_z_hat[i];
            float pi = wP[i];
            float inv_pi = 1.0f / pi;

            float yi = xi - inv_rho * zh;
            if (i < n_bnd) {
                yi = fminf(fmaxf(yi, wLB[i]), wUB[i]);
            } else {
                yi = fmaxf(yi, 0.0f);
            }
            float zi = zh + rho * (yi - xi);
            wY[i] = yi;
            wZ[i] = zi;

            float rp = fabsf(pi * (xi - yi));
            float rd;
            if (delassus_dual != 0) {
                float dx_i = s_rhs[i] - sigma * xi;
                rd = (it > 0) ? (inv_pi * (dx_i - wDXP[i])) : (inv_pi * (eta * (xi - xp) + rho * (yi - yh)));
                wDXP[i] = dx_i;
            } else {
                rd = inv_pi * (eta * (xi - xp) + rho * (yi - yh));
            }
            r_p_loc = fmaxf(r_p_loc, rp);
            r_d_loc = fmaxf(r_d_loc, fabsf(rd));
            float rdy = pi * (yi - yh);
            float rdz = inv_pi * (zi - zh);
            r_dy_sq_loc = fmaf(rdy, rdy, r_dy_sq_loc);
            r_dz_sq_loc = fmaf(rdz, rdz, r_dz_sq_loc);
        }

        for (int c = tid; c < n_con; c += 32) {
            int r0 = ccgo + 3 * c;
            float u0 = wX[r0 + 0] - inv_rho * w_z_hat[r0 + 0];
            float u1 = wX[r0 + 1] - inv_rho * w_z_hat[r0 + 1];
            float u2 = wX[r0 + 2] - inv_rho * w_z_hat[r0 + 2];
            float mu = mu_p[c];
            float xt = sqrtf(u0 * u0 + u1 * u1);
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f;
            if (mu * xt > -u2) {
                if (xt <= mu * u2) {
                    y0 = u0; y1 = u1; y2 = u2;
                } else {
                    float ys = (mu * xt + u2) / (mu * mu + 1.0f);
                    float yts = mu * ys / xt;
                    y0 = yts * u0; y1 = yts * u1; y2 = ys;
                }
            }

            float yv[3] = {y0, y1, y2};
            float rp_c = 0.0f;
            float z_max = 0.0f;
            #pragma unroll
            for (int comp = 0; comp < 3; ++comp) {
                int idx = r0 + comp;
                float xi = wX[idx];
                float xp = wXP[idx];
                float yh = w_y_hat[idx];
                float zh = w_z_hat[idx];
                float pi = wP[idx];
                float inv_pi = 1.0f / pi;
                float yi = yv[comp];
                float zi = zh + rho * (yi - xi);
                wY[idx] = yi;
                wZ[idx] = zi;

                float rp = fabsf(pi * (xi - yi));
                float rd;
                if (delassus_dual != 0) {
                    float dx_i = s_rhs[idx] - sigma * xi;
                    rd = (it > 0) ? (inv_pi * (dx_i - wDXP[idx])) : (inv_pi * (eta * (xi - xp) + rho * (yi - yh)));
                    wDXP[idx] = dx_i;
                } else {
                    rd = inv_pi * (eta * (xi - xp) + rho * (yi - yh));
                }
                rp_c = fmaxf(rp_c, rp);
                z_max = fmaxf(z_max, fabsf(zi));
                r_d_loc = fmaxf(r_d_loc, fabsf(rd));
                float rdy = pi * (yi - yh);
                float rdz = inv_pi * (zi - zh);
                r_dy_sq_loc = fmaf(rdy, rdy, r_dy_sq_loc);
                r_dz_sq_loc = fmaf(rdz, rdz, r_dz_sq_loc);
            }
            if (rel_tol > 0.0f && primal_tol > 0.0f) {
                rp_c *= primal_tol / (primal_tol + rel_tol * z_max);
            }
            r_p_loc = fmaxf(r_p_loc, rp_c);
        }

        // 4. Warp reductions
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            r_p_loc = fmaxf(r_p_loc, __shfl_xor_sync(0xffffffffu, r_p_loc, o, 32));
            r_d_loc = fmaxf(r_d_loc, __shfl_xor_sync(0xffffffffu, r_d_loc, o, 32));
            r_dy_sq_loc += __shfl_xor_sync(0xffffffffu, r_dy_sq_loc, o, 32);
            r_dz_sq_loc += __shfl_xor_sync(0xffffffffu, r_dz_sq_loc, o, 32);
        }

        int conv_flag = 0;
        int restart_flag = 0;
        float a_fac = 0.0f;
        if (tid == 0) {
            iters_done = it + 1;
            r_p_final = r_p_loc;
            r_d_final = r_d_loc;
            if (it >= 1 && r_p_loc <= primal_tol && r_d_loc <= dual_tol) {
                conv_flag = 1;
                converged = 1;
            } else if (use_accel != 0) {
                float r_a = rho * r_dy_sq_loc + inv_rho * r_dz_sq_loc;
                if (r_a < restart_tol * r_a_p) {
                    float a_next = 0.5f * (1.0f + sqrtf(1.0f + 4.0f * a_p * a_p));
                    a_fac = (a_p - 1.0f) / a_next;
                    a_p = a_next;
                    r_a_p = r_a;
                } else {
                    restart_flag = 1;
                    num_restarts += 1;
                    r_a_p = r_a_p / restart_tol;
                    a_p = cfg.a_0;
                    a_fac = 0.0f;
                }
            }
        }
        conv_flag = __shfl_sync(0xffffffffu, conv_flag, 0, 32);
        if (conv_flag != 0) {
            break;
        }
        restart_flag = __shfl_sync(0xffffffffu, restart_flag, 0, 32);
        a_fac = __shfl_sync(0xffffffffu, a_fac, 0, 32);

        // 5. Extrapolate y_hat, z_hat and shift previous iterates
        for (int i = tid; i < m; i += 32) {
            float xi = wX[i];
            float yi = wY[i];
            float zi = wZ[i];
            float yp = wYP[i];
            float zp = wZP[i];
            if (use_accel == 0) {
                w_y_hat[i] = yi;
                w_z_hat[i] = zi;
            } else if (restart_flag == 0) {
                w_y_hat[i] = yi + a_fac * (yi - yp);
                w_z_hat[i] = zi + a_fac * (zi - zp);
            } else {
                w_y_hat[i] = yp;
                w_z_hat[i] = zp;
            }
            wXP[i] = xi;
            wYP[i] = yi;
            wZP[i] = zi;
        }
        __syncwarp();
    }

    // 6. Recover physical solution (lambdas, v_plus) and record status
    float* __restrict__ sLam = sol_lam.data + (size_t)w * (sol_lam.strides[0] / sizeof(float));
    float* __restrict__ sVel = sol_vel.data + (size_t)w * (sol_vel.strides[0] / sizeof(float));
    for (int i = tid; i < m; i += 32) {
        float pi = wP[i];
        sLam[i] = pi * wY[i];
        sVel[i] = wZ[i] / pi;
    }
    __syncwarp();
    for (int c = tid; c < n_con; c += 32) {
        int r0 = ccgo + 3 * c;
        float vtx = sVel[r0 + 0];
        float vty = sVel[r0 + 1];
        sVel[r0 + 2] -= mu_p[c] * sqrtf(vtx * vtx + vty * vty);
    }
    if (tid == 0) {
        status_out.data[w].converged = converged;
        status_out.data[w].iterations = iters_done;
        status_out.data[w].r_p = r_p_final;
        status_out.data[w].r_d = r_d_final;
        status_out.data[w].num_restarts = num_restarts;
        status_out.data[w].num_rho_updates = 0;
        status_out.data[w].rho = rho;
    }
    #endif
    """
)
def _padmm_loop_warp_ainv(
    w: wp.int32,
    tid: wp.int32,
    m: wp.int32,
    n_bnd: wp.int32,
    n_lim: wp.int32,
    n_con: wp.int32,
    delassus_dual: wp.int32,
    cfg: SimplePADMMConfigStruct,
    con_mu: wp.array2d[wp.float32],
    A_inv: wp.array2d[wp.float32],
    work: wp.array3d[wp.float32],
    sol_lam: wp.array2d[wp.float32],
    sol_vel: wp.array2d[wp.float32],
    status_out: wp.array[SimplePADMMStatus],
): ...


@wp.func
def _precondition_scalar(d: wp.float32) -> wp.float32:
    """Clamped inverse square-root diagonal preconditioner preserving float32 precision."""
    return wp.clamp(1.0 / wp.sqrt(wp.abs(d) + FLOAT32_EPS), _PRECOND_MIN, _PRECOND_MAX)


@wp.func
def project_to_coulomb_cone(x: wp.vec3f, mu: wp.float32) -> wp.vec3f:
    """Project 3D force/impulse ``x = [xt0, xt1, xn]`` onto the isotropic Coulomb friction cone."""
    xn = x[2]
    xt_norm = wp.sqrt(x[0] * x[0] + x[1] * x[1])
    y = wp.vec3f(0.0, 0.0, 0.0)
    # Polar-cone test precedes membership test so mu == 0 projects (0, 0, -xn) to 0.
    if mu * xt_norm > -xn:
        if xt_norm <= mu * xn:
            y = x
        else:
            ys = (mu * xt_norm + xn) / (mu * mu + 1.0)
            yts = mu * ys / xt_norm
            y = wp.vec3f(yts * x[0], yts * x[1], ys)
    return y


@functools.cache
def make_assemble_precond_cholesky_kernel(block_dim: int, has_multi_art: bool, invert_small: bool):
    """Build block-per-world Delassus assembly, preconditioning, and Cholesky setup kernel.

    When ``invert_small`` is True and ``block_dim == 32``, systems with ``m <= 128``
    also invert ``L -> A^{-1} = L^{-T} L^{-1}`` in place inside ``L_mat`` so the
    subsequent PADMM loop executes zero-dependency coalesced GEMVs.
    """
    _B = int(block_dim)
    _SINGLE_WARP = _B == 32
    _IS_CPU_1 = _B == 1
    _MULTI_ART = bool(has_multi_art)
    _INVERT_SMALL = bool(invert_small) and _SINGLE_WARP

    @wp.kernel(module="unique", module_options={"enable_backward": False, "default_grid_stride": False})
    def _assemble_precond_cholesky(
        max_rows_per_world: wp.int32,
        max_art_dofs: wp.int32,
        max_bnd_per_world: wp.int32,
        max_lim_per_world: wp.int32,
        max_con_per_world: wp.int32,
        cfg: SimplePADMMConfigStruct,
        world_n_bnd: wp.array[wp.int32],
        world_n_lim: wp.array[wp.int32],
        world_n_con: wp.array[wp.int32],
        world_dim: wp.array[wp.int32],
        art_dof_count: wp.array[wp.int32],
        row_art0: wp.array2d[wp.int32],
        row_art1: wp.array2d[wp.int32],
        row_min_dof0: wp.array2d[wp.int32],
        row_min_dof1: wp.array2d[wp.int32],
        row_W0: wp.array[wp.float32],
        row_W1: wp.array[wp.float32],
        row_compliance: wp.array2d[wp.float32],
        con_mu: wp.array2d[wp.float32],
        row_vf: wp.array2d[wp.float32],
        bound_lower: wp.array2d[wp.float32],
        bound_upper: wp.array2d[wp.float32],
        init_lam: wp.array2d[wp.float32],
        init_vel: wp.array2d[wp.float32],
        # Outputs
        G_col: wp.array2d[wp.float32],
        L_mat: wp.array2d[wp.float32],
        work: wp.array3d[wp.float32],
    ):
        w, tid = wp.tid()
        m = world_dim[w]
        if m <= 0:
            return

        n_bnd = wp.min(world_n_bnd[w], max_bnd_per_world)
        n_lim = wp.min(world_n_lim[w], max_lim_per_world)
        n_con = wp.min(world_n_con[w], max_con_per_world)
        ccgo = n_bnd + n_lim

        if wp.static(_INVERT_SMALL and (not _MULTI_ART)):
            if m <= 128:
                _assemble_precond_cholesky_ainv_warp(
                    w,
                    tid,
                    m,
                    n_bnd,
                    n_lim,
                    n_con,
                    max_rows_per_world,
                    max_art_dofs,
                    cfg,
                    art_dof_count,
                    row_art1,
                    row_min_dof1,
                    row_W1,
                    row_compliance,
                    con_mu,
                    row_vf,
                    bound_lower,
                    bound_upper,
                    init_lam,
                    init_vel,
                    L_mat,
                    work,
                )
                return

        # 0. Assemble active Delassus lower triangle G_col = W W^T + diag(c)
        w_dof_base = w * max_art_dofs * max_rows_per_world
        for col in range(m):
            a1_j = row_art1[w, col]
            min1_j = row_min_dof1[w, col]
            if wp.static(_MULTI_ART):
                a0_j = row_art0[w, col]
                min0_j = row_min_dof0[w, col]
            col_off = col * m
            for row in range(col + tid, m, _B):
                a1_i = row_art1[w, row]
                acc = wp.float32(0.0)
                if a1_i >= 0 and a1_i == a1_j:
                    n_d = art_dof_count[a1_i]
                    k0 = wp.max(row_min_dof1[w, row], min1_j)
                    for k in range(k0, n_d):
                        k_off = w_dof_base + k * max_rows_per_world
                        acc += row_W1[k_off + row] * row_W1[k_off + col]
                if wp.static(_MULTI_ART):
                    a0_i = row_art0[w, row]
                    if a0_i >= 0 and a0_i == a0_j:
                        n_d = art_dof_count[a0_i]
                        k0 = wp.max(row_min_dof0[w, row], min0_j)
                        for k in range(k0, n_d):
                            k_off = w_dof_base + k * max_rows_per_world
                            acc += row_W0[k_off + row] * row_W0[k_off + col]
                    if a1_i >= 0 and a1_i == a0_j:
                        n_d = art_dof_count[a1_i]
                        k0 = wp.max(row_min_dof1[w, row], min0_j)
                        for k in range(k0, n_d):
                            k_off = w_dof_base + k * max_rows_per_world
                            acc += row_W1[k_off + row] * row_W0[k_off + col]
                    if a0_i >= 0 and a0_i == a1_j:
                        n_d = art_dof_count[a0_i]
                        k0 = wp.max(row_min_dof0[w, row], min1_j)
                        for k in range(k0, n_d):
                            k_off = w_dof_base + k * max_rows_per_world
                            acc += row_W0[k_off + row] * row_W1[k_off + col]
                if row == col:
                    acc += row_compliance[w, row]
                G_col[w, col_off + row] = acc
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        elif wp.static(not _IS_CPU_1):
            _block_sync()

        # 1. Diagonal block-isotropic preconditioner P
        if cfg.preconditioning != 0:
            for i in range(tid, ccgo, _B):
                work[w, _WK_P, i] = _precondition_scalar(G_col[w, i * m + i])
            for c in range(tid, n_con, _B):
                r0 = ccgo + 3 * c
                d0 = G_col[w, r0 * m + r0]
                d1 = G_col[w, (r0 + 1) * m + (r0 + 1)]
                d2 = G_col[w, (r0 + 2) * m + (r0 + 2)]
                p_c = _precondition_scalar(wp.max(d0, wp.max(d1, d2)))
                work[w, _WK_P, r0 + 0] = p_c
                work[w, _WK_P, r0 + 1] = p_c
                work[w, _WK_P, r0 + 2] = p_c
        else:
            for i in range(tid, m, _B):
                work[w, _WK_P, i] = wp.float32(1.0)
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        elif wp.static(not _IS_CPU_1):
            _block_sync()

        # 2. Scale Delassus -> D_col, populate L_mat lower triangle + sigma*I, scale vectors
        sigma = cfg.eta + cfg.rho_0
        for col in range(m):
            p_col = work[w, _WK_P, col] if cfg.preconditioning != 0 else wp.float32(1.0)
            col_off = col * m
            for row in range(col + tid, m, _B):
                val = G_col[w, col_off + row]
                if cfg.preconditioning != 0:
                    val *= work[w, _WK_P, row] * p_col
                    G_col[w, col_off + row] = val
                if row == col:
                    val += sigma
                L_mat[w, col_off + row] = val

        for i in range(tid, m, _B):
            pi = work[w, _WK_P, i]
            inv_pi = 1.0 / pi
            work[w, _WK_VF, i] = row_vf[w, i] * pi
            if i < n_bnd:
                work[w, _WK_LB, i] = bound_lower[w, i] * inv_pi
                work[w, _WK_UB, i] = bound_upper[w, i] * inv_pi
            x0 = init_lam[w, i] * inv_pi
            z0 = init_vel[w, i] * pi
            work[w, _WK_XP, i] = x0
            work[w, _WK_YP, i] = x0
            work[w, _WK_Y_HAT, i] = x0
            work[w, _WK_ZP, i] = z0
            work[w, _WK_Z_HAT, i] = z0
            work[w, _WK_X, i] = x0
            work[w, _WK_Y, i] = x0
            work[w, _WK_Z, i] = z0
            work[w, _WK_DXP, i] = wp.float32(0.0)
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        elif wp.static(not _IS_CPU_1):
            _block_sync()

        # Add De Saxce correction to warm-started dual variables
        for c in range(tid, n_con, _B):
            r0 = ccgo + 3 * c
            vtx = work[w, _WK_Z_HAT, r0 + 0]
            vty = work[w, _WK_Z_HAT, r0 + 1]
            ds = con_mu[w, c] * wp.sqrt(vtx * vtx + vty * vty)
            work[w, _WK_Z_HAT, r0 + 2] += ds
            work[w, _WK_ZP, r0 + 2] += ds

        # 3. Cholesky factorization into unified packed L_mat:
        #    - L_mat[w, j * m + i] = L[i, j]      for i > j (column-major L_col)
        #    - L_mat[w, j * m + k] = L[j, k]      for k < j (row-major L_row)
        #    - L_mat[w, j * m + j] = 1 / L[j, j]  (inverse diagonal)
        for j in range(m):
            j_off = j * m
            s_diag = wp.float32(0.0)
            for i in range(j + tid, m, _B):
                s = L_mat[w, j_off + i]
                for k in range(j):
                    s -= L_mat[w, k * m + i] * L_mat[w, j_off + k]
                L_mat[w, j_off + i] = s
                if i == j:
                    s_diag = s
            if wp.static(_SINGLE_WARP):
                inv_d = wp.float32(0.0)
                if tid == 0:
                    inv_d = 1.0 / wp.sqrt(wp.max(s_diag, _CHOLESKY_MIN_PIVOT))
                    L_mat[w, j_off + j] = inv_d
                inv_d = _warp_broadcast_f32(inv_d)
            elif wp.static(_IS_CPU_1):
                inv_d = 1.0 / wp.sqrt(wp.max(s_diag, _CHOLESKY_MIN_PIVOT))
                L_mat[w, j_off + j] = inv_d
            else:
                _block_sync()
                if tid == 0:
                    L_mat[w, j_off + j] = 1.0 / wp.sqrt(wp.max(L_mat[w, j_off + j], _CHOLESKY_MIN_PIVOT))
                _block_sync()
                inv_d = L_mat[w, j_off + j]

            for i in range(j + 1 + tid, m, _B):
                val = L_mat[w, j_off + i] * inv_d
                L_mat[w, j_off + i] = val
                L_mat[w, i * m + j] = val
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            elif wp.static(not _IS_CPU_1):
                _block_sync()

        # 4. In-place inversion L -> A_inv = L^{-T} L^{-1} for small CUDA-warp systems
        if wp.static(_INVERT_SMALL):
            if m <= 128:
                _invert_cholesky_to_ainv_warp(w, tid, m, L_mat)

    return _assemble_precond_cholesky


@functools.cache
def make_solve_padmm_loop_kernel(
    block_dim: int,
    use_adaptive_rho: bool,
    use_delassus_dual: bool,
):
    """Build a Nesterov-accelerated PADMM iteration kernel.

    Launch via ``wp.launch_tiled(kernel, dim=num_worlds, block_dim=block_dim)``.
    For fixed penalty on CUDA warps (``block_dim == 32``), worlds with ``m <= 128``
    run the zero-spill native ``A_inv @ rhs`` loop; larger worlds and CPU run the
    exact packed-Cholesky triangular-solve loop.
    """
    _B = int(block_dim)
    _SINGLE_WARP = _B == 32
    _IS_CPU_1 = _B == 1
    _USE_WARP_OPS = _SINGLE_WARP or _IS_CPU_1
    _ADAPTIVE_RHO = bool(use_adaptive_rho)
    _DELASSUS_DUAL = bool(use_delassus_dual)
    _USE_AINV_FAST = _SINGLE_WARP and (not _ADAPTIVE_RHO)

    @wp.kernel(module="unique", module_options={"enable_backward": False, "default_grid_stride": False})
    def _solve_padmm_loop(
        max_bnd_per_world: wp.int32,
        max_lim_per_world: wp.int32,
        max_con_per_world: wp.int32,
        cfg: SimplePADMMConfigStruct,
        world_n_bnd: wp.array[wp.int32],
        world_n_lim: wp.array[wp.int32],
        world_n_con: wp.array[wp.int32],
        world_dim: wp.array[wp.int32],
        con_mu: wp.array2d[wp.float32],
        G_col: wp.array2d[wp.float32],
        L_mat: wp.array2d[wp.float32],
        work: wp.array3d[wp.float32],
        sol_lam: wp.array2d[wp.float32],
        sol_vel: wp.array2d[wp.float32],
        status_out: wp.array[SimplePADMMStatus],
    ):
        w, tid = wp.tid()
        m = world_dim[w]
        if m <= 0:
            if tid == 0:
                st = SimplePADMMStatus()
                st.converged = wp.int32(1)
                st.iterations = wp.int32(0)
                st.r_p = wp.float32(0.0)
                st.r_d = wp.float32(0.0)
                st.num_restarts = wp.int32(0)
                st.num_rho_updates = wp.int32(0)
                st.rho = cfg.rho_0
                status_out[w] = st
            return

        n_bnd = wp.min(world_n_bnd[w], max_bnd_per_world)
        n_lim = wp.min(world_n_lim[w], max_lim_per_world)
        n_con = wp.min(world_n_con[w], max_con_per_world)

        if wp.static(_USE_AINV_FAST):
            if m <= 128:
                _padmm_loop_warp_ainv(
                    w,
                    tid,
                    m,
                    n_bnd,
                    n_lim,
                    n_con,
                    wp.int32(1) if wp.static(_DELASSUS_DUAL) else wp.int32(0),
                    cfg,
                    con_mu,
                    L_mat,
                    work,
                    sol_lam,
                    sol_vel,
                    status_out,
                )
                return

        ccgo = n_bnd + n_lim

        if wp.static(not _USE_WARP_OPS):
            sh_a = wp.tile_zeros(shape=_B, dtype=wp.float32, storage="shared")
            sh_b = wp.tile_zeros(shape=_B, dtype=wp.float32, storage="shared")
            sh_c = wp.tile_zeros(shape=_B, dtype=wp.float32, storage="shared")
            sh_d = wp.tile_zeros(shape=_B, dtype=wp.float32, storage="shared")
            sh_ctrl = wp.tile_zeros(shape=4, dtype=wp.int32, storage="shared")
            sh_scalars = wp.tile_zeros(shape=4, dtype=wp.float32, storage="shared")

        eta = cfg.eta
        rho = cfg.rho_0
        a_p = cfg.a_0
        r_a_p = wp.float32(FLOAT32_MAX)
        converged = wp.int32(0)
        iters_done = wp.int32(0)
        r_p_final = wp.float32(0.0)
        r_d_final = wp.float32(0.0)
        num_restarts = wp.int32(0)
        num_rho_updates = wp.int32(0)

        for it in range(cfg.max_iterations):
            inv_rho = 1.0 / rho
            sigma = eta + rho

            for i in range(tid, m, _B):
                s_i = wp.float32(0.0)
                if i >= ccgo:
                    c_off = i - ccgo
                    cid = c_off // 3
                    if c_off - 3 * cid == 2:
                        r0 = ccgo + 3 * cid
                        vtx = work[w, _WK_Z_HAT, r0 + 0]
                        vty = work[w, _WK_Z_HAT, r0 + 1]
                        s_i = con_mu[w, cid] * wp.sqrt(vtx * vtx + vty * vty)
                rhs_i = (
                    -work[w, _WK_VF, i]
                    - s_i
                    + eta * work[w, _WK_XP, i]
                    + rho * work[w, _WK_Y_HAT, i]
                    + work[w, _WK_Z_HAT, i]
                )
                if wp.static(_DELASSUS_DUAL):
                    work[w, _WK_RHS, i] = rhs_i
                work[w, _WK_U, i] = rhs_i
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            elif wp.static(not _IS_CPU_1):
                _block_sync()

            for j in range(m):
                j_off = j * m
                uj = wp.float32(0.0)
                if tid == 0:
                    uj = work[w, _WK_U, j] * L_mat[w, j_off + j]
                    work[w, _WK_U, j] = uj
                if wp.static(_SINGLE_WARP):
                    uj = _warp_broadcast_f32(uj)
                elif wp.static(not _IS_CPU_1):
                    _block_sync()
                    uj = work[w, _WK_U, j]
                for i in range(j + 1 + tid, m, _B):
                    work[w, _WK_U, i] -= L_mat[w, j_off + i] * uj
                if wp.static(_SINGLE_WARP):
                    _warp_sync()
                elif wp.static(not _IS_CPU_1):
                    _block_sync()

            for j_rev in range(m):
                j = m - 1 - j_rev
                j_off = j * m
                xj = wp.float32(0.0)
                if tid == 0:
                    xj = work[w, _WK_U, j] * L_mat[w, j_off + j]
                    work[w, _WK_X, j] = xj
                if wp.static(_SINGLE_WARP):
                    xj = _warp_broadcast_f32(xj)
                elif wp.static(not _IS_CPU_1):
                    _block_sync()
                    xj = work[w, _WK_X, j]
                for k in range(tid, j, _B):
                    work[w, _WK_U, k] -= L_mat[w, j_off + k] * xj
                if wp.static(_SINGLE_WARP):
                    _warp_sync()
                elif wp.static(not _IS_CPU_1):
                    _block_sync()

            # Projection (y), dual update (z), and residuals
            r_p_loc = wp.float32(0.0)
            r_d_loc = wp.float32(0.0)
            r_dy_sq_loc = wp.float32(0.0)
            r_dz_sq_loc = wp.float32(0.0)

            for i in range(tid, ccgo, _B):
                xi = work[w, _WK_X, i]
                xp = work[w, _WK_XP, i]
                yh = work[w, _WK_Y_HAT, i]
                zh = work[w, _WK_Z_HAT, i]
                pi = work[w, _WK_P, i]
                inv_pi = 1.0 / pi

                yi = xi - inv_rho * zh
                if i < n_bnd:
                    yi = wp.clamp(yi, work[w, _WK_LB, i], work[w, _WK_UB, i])
                else:
                    yi = wp.max(yi, wp.float32(0.0))
                zi = zh + rho * (yi - xi)

                work[w, _WK_Y, i] = yi
                work[w, _WK_Z, i] = zi

                rp = wp.abs(pi * (xi - yi))
                if wp.static(_DELASSUS_DUAL):
                    dx_i = work[w, _WK_RHS, i] - sigma * xi
                    if it > 0:
                        rd = inv_pi * (dx_i - work[w, _WK_DXP, i])
                    else:
                        rd = inv_pi * (eta * (xi - xp) + rho * (yi - yh))
                    work[w, _WK_DXP, i] = dx_i
                else:
                    rd = inv_pi * (eta * (xi - xp) + rho * (yi - yh))

                r_p_loc = wp.max(r_p_loc, rp)
                r_d_loc = wp.max(r_d_loc, wp.abs(rd))
                rdy = pi * (yi - yh)
                rdz = inv_pi * (zi - zh)
                r_dy_sq_loc += rdy * rdy
                r_dz_sq_loc += rdz * rdz

            for c in range(tid, n_con, _B):
                r0 = ccgo + 3 * c
                u0_c = work[w, _WK_X, r0 + 0] - inv_rho * work[w, _WK_Z_HAT, r0 + 0]
                u1_c = work[w, _WK_X, r0 + 1] - inv_rho * work[w, _WK_Z_HAT, r0 + 1]
                u2_c = work[w, _WK_X, r0 + 2] - inv_rho * work[w, _WK_Z_HAT, r0 + 2]
                y_proj = project_to_coulomb_cone(wp.vec3f(u0_c, u1_c, u2_c), con_mu[w, c])

                rp_c = wp.float32(0.0)
                z_max = wp.float32(0.0)
                for comp in range(3):
                    idx = r0 + comp
                    xi = work[w, _WK_X, idx]
                    xp = work[w, _WK_XP, idx]
                    yh = work[w, _WK_Y_HAT, idx]
                    zh = work[w, _WK_Z_HAT, idx]
                    pi = work[w, _WK_P, idx]
                    inv_pi = 1.0 / pi
                    yi = y_proj[comp]
                    zi = zh + rho * (yi - xi)

                    work[w, _WK_Y, idx] = yi
                    work[w, _WK_Z, idx] = zi

                    rp = wp.abs(pi * (xi - yi))
                    if wp.static(_DELASSUS_DUAL):
                        dx_i = work[w, _WK_RHS, idx] - sigma * xi
                        if it > 0:
                            rd = inv_pi * (dx_i - work[w, _WK_DXP, idx])
                        else:
                            rd = inv_pi * (eta * (xi - xp) + rho * (yi - yh))
                        work[w, _WK_DXP, idx] = dx_i
                    else:
                        rd = inv_pi * (eta * (xi - xp) + rho * (yi - yh))

                    rp_c = wp.max(rp_c, rp)
                    z_max = wp.max(z_max, wp.abs(zi))
                    r_d_loc = wp.max(r_d_loc, wp.abs(rd))
                    rdy = pi * (yi - yh)
                    rdz = inv_pi * (zi - zh)
                    r_dy_sq_loc += rdy * rdy
                    r_dz_sq_loc += rdz * rdz

                if cfg.contact_primal_relative_tolerance > 0.0 and cfg.primal_tolerance > 0.0:
                    rp_c *= cfg.primal_tolerance / (
                        cfg.primal_tolerance + cfg.contact_primal_relative_tolerance * z_max
                    )
                r_p_loc = wp.max(r_p_loc, rp_c)

            if wp.static(_USE_WARP_OPS):
                r_p_max = _warp_reduce_max(r_p_loc)
                r_d_max = _warp_reduce_max(r_d_loc)
                r_dy_sq = _warp_reduce_sum(r_dy_sq_loc)
                r_dz_sq = _warp_reduce_sum(r_dz_sq_loc)
            else:
                wp.tile_scatter_masked(sh_a, tid, r_p_loc, True)
                wp.tile_scatter_masked(sh_b, tid, r_d_loc, True)
                wp.tile_scatter_masked(sh_c, tid, r_dy_sq_loc, True)
                wp.tile_scatter_masked(sh_d, tid, r_dz_sq_loc, True)
                r_p_max = wp.tile_max(sh_a)[0]
                r_d_max = wp.tile_max(sh_b)[0]
                r_dy_sq = wp.tile_sum(sh_c)[0]
                r_dz_sq = wp.tile_sum(sh_d)[0]

            conv_bit = wp.int32(0)
            restart_bit = wp.int32(0)
            rho_changed_bit = wp.int32(0)
            a_factor = wp.float32(0.0)
            new_rho = rho

            if tid == 0:
                iters_done = it + 1
                r_p_final = r_p_max
                r_d_final = r_d_max

                if it >= 1 and r_p_max <= cfg.primal_tolerance and r_d_max <= cfg.dual_tolerance:
                    conv_bit = wp.int32(1)
                    converged = wp.int32(1)
                else:
                    if cfg.use_acceleration != 0:
                        r_a = rho * r_dy_sq + inv_rho * r_dz_sq
                        if r_a < cfg.restart_tolerance * r_a_p:
                            a_next = 0.5 * (1.0 + wp.sqrt(1.0 + 4.0 * a_p * a_p))
                            a_factor = (a_p - 1.0) / a_next
                            a_p = a_next
                            r_a_p = r_a
                        else:
                            restart_bit = wp.int32(1)
                            num_restarts += 1
                            r_a_p = r_a_p / cfg.restart_tolerance
                            a_p = cfg.a_0
                            a_factor = wp.float32(0.0)

                    if wp.static(_ADAPTIVE_RHO):
                        if cfg.penalty_update_freq > 0 and iters_done % cfg.penalty_update_freq == 0:
                            if r_p_max > cfg.alpha * r_d_max:
                                cand = wp.min(rho * cfg.tau, cfg.rho_max)
                                if cand != rho:
                                    new_rho = cand
                                    rho_changed_bit = wp.int32(1)
                                    num_rho_updates += 1
                                    a_p = cfg.a_0
                                    r_a_p = wp.float32(FLOAT32_MAX)
                            elif r_d_max > cfg.alpha * r_p_max:
                                cand = wp.max(rho / cfg.tau, cfg.rho_min)
                                if cand != rho:
                                    new_rho = cand
                                    rho_changed_bit = wp.int32(1)
                                    num_rho_updates += 1
                                    a_p = cfg.a_0
                                    r_a_p = wp.float32(FLOAT32_MAX)

            if wp.static(_USE_WARP_OPS):
                conv_flag = _warp_broadcast_i32(conv_bit)
                restart_flag = _warp_broadcast_i32(restart_bit)
                a_fac = _warp_broadcast_f32(a_factor)
                if wp.static(_ADAPTIVE_RHO):
                    rho_changed_flag = _warp_broadcast_i32(rho_changed_bit)
                    rho = _warp_broadcast_f32(new_rho)
                else:
                    rho_changed_flag = wp.int32(0)
            else:
                wp.tile_scatter_masked(sh_ctrl, 0, conv_bit, tid == 0)
                wp.tile_scatter_masked(sh_ctrl, 1, restart_bit, tid == 0)
                wp.tile_scatter_masked(sh_ctrl, 2, rho_changed_bit, tid == 0)
                wp.tile_scatter_masked(sh_scalars, 0, a_factor, tid == 0)
                wp.tile_scatter_masked(sh_scalars, 1, new_rho, tid == 0)
                _block_sync()
                conv_flag = sh_ctrl[0]
                restart_flag = sh_ctrl[1]
                rho_changed_flag = sh_ctrl[2]
                a_fac = sh_scalars[0]
                rho = sh_scalars[1]

            if conv_flag != 0:
                break

            for i in range(tid, m, _B):
                xi = work[w, _WK_X, i]
                yi = work[w, _WK_Y, i]
                zi = work[w, _WK_Z, i]
                yp = work[w, _WK_YP, i]
                zp = work[w, _WK_ZP, i]

                if rho_changed_flag != 0 or cfg.use_acceleration == 0:
                    work[w, _WK_Y_HAT, i] = yi
                    work[w, _WK_Z_HAT, i] = zi
                elif restart_flag == 0:
                    work[w, _WK_Y_HAT, i] = yi + a_fac * (yi - yp)
                    work[w, _WK_Z_HAT, i] = zi + a_fac * (zi - zp)
                else:
                    work[w, _WK_Y_HAT, i] = yp
                    work[w, _WK_Z_HAT, i] = zp

                work[w, _WK_XP, i] = xi
                work[w, _WK_YP, i] = yi
                work[w, _WK_ZP, i] = zi
            if wp.static(_SINGLE_WARP):
                _warp_sync()
            elif wp.static(not _IS_CPU_1):
                _block_sync()

            if wp.static(_ADAPTIVE_RHO):
                if rho_changed_flag != 0:
                    sigma_new = eta + rho
                    for col in range(m):
                        col_off = col * m
                        for row in range(col + tid, m, _B):
                            val = G_col[w, col_off + row]
                            if row == col:
                                val += sigma_new
                            L_mat[w, col_off + row] = val
                    if wp.static(_SINGLE_WARP):
                        _warp_sync()
                    elif wp.static(not _IS_CPU_1):
                        _block_sync()

                    for j in range(m):
                        j_off = j * m
                        s_diag = wp.float32(0.0)
                        for i in range(j + tid, m, _B):
                            s = L_mat[w, j_off + i]
                            for k in range(j):
                                s -= L_mat[w, k * m + i] * L_mat[w, j_off + k]
                            L_mat[w, j_off + i] = s
                            if i == j:
                                s_diag = s
                        if wp.static(_SINGLE_WARP):
                            inv_d = wp.float32(0.0)
                            if tid == 0:
                                inv_d = 1.0 / wp.sqrt(wp.max(s_diag, _CHOLESKY_MIN_PIVOT))
                                L_mat[w, j_off + j] = inv_d
                            inv_d = _warp_broadcast_f32(inv_d)
                        elif wp.static(_IS_CPU_1):
                            inv_d = 1.0 / wp.sqrt(wp.max(s_diag, _CHOLESKY_MIN_PIVOT))
                            L_mat[w, j_off + j] = inv_d
                        else:
                            _block_sync()
                            if tid == 0:
                                L_mat[w, j_off + j] = 1.0 / wp.sqrt(wp.max(L_mat[w, j_off + j], _CHOLESKY_MIN_PIVOT))
                            _block_sync()
                            inv_d = L_mat[w, j_off + j]
                        for i in range(j + 1 + tid, m, _B):
                            val = L_mat[w, j_off + i] * inv_d
                            L_mat[w, j_off + i] = val
                            L_mat[w, i * m + j] = val
                        if wp.static(_SINGLE_WARP):
                            _warp_sync()
                        elif wp.static(not _IS_CPU_1):
                            _block_sync()

        # Recover physical solution (lambdas, v_plus) and record status
        for i in range(tid, m, _B):
            pi = work[w, _WK_P, i]
            sol_lam[w, i] = pi * work[w, _WK_Y, i]
            sol_vel[w, i] = work[w, _WK_Z, i] / pi
        if wp.static(_SINGLE_WARP):
            _warp_sync()
        elif wp.static(not _IS_CPU_1):
            _block_sync()

        for c in range(tid, n_con, _B):
            r0 = ccgo + 3 * c
            vtx = sol_vel[w, r0 + 0]
            vty = sol_vel[w, r0 + 1]
            sol_vel[w, r0 + 2] -= con_mu[w, c] * wp.sqrt(vtx * vtx + vty * vty)

        if tid == 0:
            st = SimplePADMMStatus()
            st.converged = converged
            st.iterations = iters_done
            st.r_p = r_p_final
            st.r_d = r_d_final
            st.num_restarts = num_restarts
            st.num_rho_updates = num_rho_updates
            st.rho = rho
            status_out[w] = st

    return _solve_padmm_loop


@wp.kernel
def write_world_residual(
    cfg: SimplePADMMConfigStruct,
    status: wp.array[SimplePADMMStatus],
    world_residual: wp.array[wp.float32],
):
    """Write per-world terminal residual normalized by stopping tolerances."""
    w = wp.tid()
    st = status[w]
    rp = st.r_p / cfg.primal_tolerance if cfg.primal_tolerance > 0.0 else (0.0 if st.r_p == 0.0 else FLOAT32_MAX)
    rd = st.r_d / cfg.dual_tolerance if cfg.dual_tolerance > 0.0 else (0.0 if st.r_d == 0.0 else FLOAT32_MAX)
    world_residual[w] = wp.max(rp, rd)
