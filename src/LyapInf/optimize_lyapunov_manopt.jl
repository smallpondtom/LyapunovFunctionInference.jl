export optimize_lyapunov_manopt, zubov_cost, frank_wolfe_gap

# =============================================================================
# Manifold-optimization solvers for the LyapInf problem
#
#   minimize   J(P) = (1/K) Σ_k r_k(P)²,
#              r_k(P) = ż_k'Pz_k + z_k'Pż_k + h_k (1 - z_k'Pz_k)
#   subject to lo·I ⪯ P ⪯ hi·I,   lo = α,  hi = (1 - α)/ν  (ν = polynomial_order ÷ 2)
#
# Two methods, both on the manifold Sym⁺⁺(d) with the affine-invariant metric
# (Manifolds.jl `SymmetricPositiveDefinite`), solved with Manopt.jl:
#
#   "barrier"       J_τ(P) = J(P) - τ[logdet(P - lo I) + logdet(hi I - P)],
#                   minimized over P for a decreasing sequence of τ with warm
#                   starts (interior-point continuation).  J_τ = +Inf outside
#                   the open interval, which the line search / trust region
#                   treats as a rejected step.
#
#   "parametrized"  P(X) = lo I + (hi - lo) X (I + X)⁻¹,  X ∈ Sym⁺⁺(d),
#                   a diffeomorphism from Sym⁺⁺(d) onto the open interval.
#                   J∘P is minimized over X in a single solve, no barrier.
#                   Stationary points of J∘P are exactly the minimizers of J
#                   over the open interval (J convex, the map a diffeomorphism).
#
# Both methods report the Frank–Wolfe gap
#   gap(P) = ⟨∇J(P), P⟩ - min_{lo I ⪯ P' ⪯ hi I} ⟨∇J(P), P'⟩  ≥  J(P) - J*,
# a computable bound on suboptimality for the constrained problem, which is
# used as the stopping test.  (The Riemannian gradient norm alone is not a
# reliable test for the parametrized method near an active bound.)
#
# The eigenvalue interval presumes the data were scaled so that ‖x_k‖ ≤ 1
# (unit-ball normalization); the scaling itself is left to the caller.
# =============================================================================


# -----------------------------------------------------------------------------
# Zubov residual machinery in Gram-matrix form (no Θ matrix is formed)
# -----------------------------------------------------------------------------

"""
    ZubovData(X, Xdot, Q, ν)

Precomputed SOS basis snapshots `Z`, `Zdot` (d × K) and auxiliary values
`h_k = x_k'Qx_k` used by the manifold solvers.
"""
struct ZubovData{T<:Real}
    Z::Matrix{T}
    Zdot::Matrix{T}
    h::Vector{T}
end

function ZubovData(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray, ν::Int) where {T<:Real}
    Z, Zdot = sos_basis_snapshots(X, Xdot, ν)
    h = vec(sum(X .* (Q * X), dims=1))
    return ZubovData{T}(Matrix{T}(Z), Matrix{T}(Zdot), Vector{T}(h))
end

_symm(A::AbstractMatrix) = (A + A') / 2

"""
    zubov_residuals(D, P) → r

Residuals `r_k = ż_k'Pz_k + z_k'Pż_k + h_k(1 - z_k'Pz_k)` for all data pairs.
"""
function zubov_residuals(D::ZubovData, P::AbstractMatrix)
    PZ = P * D.Z
    zPz = vec(sum(D.Z .* PZ, dims=1))
    zdPz = vec(sum(D.Zdot .* PZ, dims=1))
    return 2 .* zdPz .+ D.h .* (1 .- zPz)
end

"""
    zubov_cost(D, P) → J

Mean-squared Zubov residual `J(P) = (1/K) Σ_k r_k(P)²`.
"""
function zubov_cost(D::ZubovData, P::AbstractMatrix)
    r = zubov_residuals(D, P)
    return sum(abs2, r) / length(r)
end

# (2/K) Σ_k w_k G_k with G_k = ż_k z_k' + z_k ż_k' - h_k z_k z_k'
function _assemble(D::ZubovData, w::AbstractVector)
    K = length(w)
    Zw = D.Z .* w'
    Zwh = D.Z .* (w .* D.h)'
    M = D.Zdot * Zw'
    return (2 / K) .* (M .+ M' .- Zwh * D.Z')
end

"""
    zubov_egrad(D, P) → (E, r)

Euclidean gradient `E = ∇J(P) = (2/K) Σ_k r_k G_k` and the residuals `r`.
"""
function zubov_egrad(D::ZubovData, P::AbstractMatrix)
    r = zubov_residuals(D, P)
    return _assemble(D, r), r
end

"""
    zubov_ehess(D, U) → ∇²J[U]

Euclidean Hessian of `J` applied to a symmetric direction `U`:
`∇²J[U] = (2/K) Σ_k ⟨G_k, U⟩ G_k`. Independent of `P` since `J` is quadratic.
"""
function zubov_ehess(D::ZubovData, U::AbstractMatrix)
    UZ = U * D.Z
    s = 2 .* vec(sum(D.Zdot .* UZ, dims=1)) .- D.h .* vec(sum(D.Z .* UZ, dims=1))
    return _assemble(D, s)
end


# -----------------------------------------------------------------------------
# Eigenvalue interval helpers
# -----------------------------------------------------------------------------

"""
    interval_bounds(options, ν) → (lo, hi)

Lower bound `lo = options.α` and upper bound `hi = options.manopt_upper`
(default `(1 - α)/ν`) of the eigenvalue interval `lo I ⪯ P ⪯ hi I`.
"""
function interval_bounds(options::LyapInfOptions, ν::Int)
    lo = float(options.α)
    hi = isnothing(options.manopt_upper) ? (1 - lo) / ν : float(options.manopt_upper)
    @assert lo > 0 "The lower eigenvalue bound α must be positive."
    @assert lo < hi "The eigenvalue interval is empty: need α < $(hi) (α ≤ 1/(ν+1) with the default upper bound)."
    return lo, hi
end

"""
    frank_wolfe_gap(E, P, lo, hi) → gap

Frank-Wolfe (linear-minimization) duality gap of the convex problem
`min J` over `{lo I ⪯ P ⪯ hi I}` at the feasible point `P` with gradient `E`:
`gap = ⟨E, P⟩ - min_{P'} ⟨E, P'⟩ ≥ J(P) - J*`. The minimum is closed form:
eigen-directions of `E` with positive eigenvalue get `lo`, the others `hi`.
"""
function frank_wolfe_gap(E::AbstractMatrix, P::AbstractMatrix, lo::Real, hi::Real)
    e = eigvals(Symmetric(Matrix(E)))
    lin_min = sum(ej >= 0 ? lo * ej : hi * ej for ej in e)
    return dot(E, P) - lin_min
end

"""
    project_into_interval(P, lo, hi; margin=0.05) → P̂

Clip the eigenvalues of `P` into `[lo + δ, hi - δ]`, `δ = margin (hi - lo)`,
so that the result is strictly feasible.
"""
function project_into_interval(P::AbstractMatrix, lo::Real, hi::Real; margin::Real=0.05)
    F = eigen(Symmetric(Matrix(P)))
    δ = margin * (hi - lo)
    λ = clamp.(F.values, lo + δ, hi - δ)
    return _symm(F.vectors * Diagonal(λ) * F.vectors')
end

# Initial Gram matrix: Pi (d × d), or Pi (n × n) placed in the leading block
# (state monomials) and padded with the interval midpoint, or the midpoint.
function initial_gram(Pi, n::Int, d::Int, lo::Real, hi::Real; margin::Real=0.05)
    mid = (lo + hi) / 2
    P0 = Matrix{Float64}(mid * I, d, d)
    if !isnothing(Pi)
        m = size(Pi, 1)
        if m == d
            P0 = Matrix{Float64}(Pi)
        elseif m == n && n < d
            P0[1:n, 1:n] .= Matrix{Float64}(Pi)
        end
    end
    return project_into_interval(P0, lo, hi; margin=margin)
end


# -----------------------------------------------------------------------------
# Riemannian conversions on Sym⁺⁺(d), affine-invariant metric
#   grad f(P)     = P ∇f(P) P
#   Hess f(P)[U]  = P ∇²f(P)[U] P + sym(U ∇f(P) P)
#   ‖U‖_P         = ‖P^{-1/2} U P^{-1/2}‖_F
# -----------------------------------------------------------------------------
_rgrad_spd(P::AbstractMatrix, E::AbstractMatrix) = _symm(P * E * P)
_rhess_spd(P::AbstractMatrix, E::AbstractMatrix, H::AbstractMatrix, U::AbstractMatrix) =
    _symm(P * H * P + _symm(U * E * P))

function _spd_norm(P::AbstractMatrix, U::AbstractMatrix)
    C = cholesky(Symmetric(Matrix(P)))
    W = (C.L \ U) / C.L'
    return norm(W)
end

# Inner Manopt solve with the configured solver and stopping criterion.
function _run_manopt(M, f, g, H, p0, options::LyapInfOptions, maxiter::Int)
    sc = StopAfterIteration(maxiter) | StopWhenGradientNormLess(float(options.manopt_grad_tol))
    solver = options.manopt_solver
    if solver == "trust_regions"
        kw = isnothing(options.manopt_tr_radius) ? (;) :
             (; max_trust_region_radius=float(options.manopt_tr_radius))
        if isnothing(H)
            return trust_regions(M, f, g, p0; stopping_criterion=sc, kw...)
        else
            return trust_regions(M, f, g, H, p0; stopping_criterion=sc, kw...)
        end
    elseif solver == "conjugate_gradient"
        return conjugate_gradient_descent(M, f, g, p0; stopping_criterion=sc)
    else
        return gradient_descent(M, f, g, p0; stopping_criterion=sc)
    end
end

# Small cache so that the Hessian closure can reuse ∇J(P) computed by the
# gradient closure at the same point (Manopt calls Hess many times per step).
mutable struct _GradCache
    P::Matrix{Float64}
    E::Matrix{Float64}
    valid::Bool
end
_GradCache(d::Int) = _GradCache(zeros(d, d), zeros(d, d), false)

function _cached_egrad!(c::_GradCache, D::ZubovData, P::AbstractMatrix)
    if c.valid && c.P == P
        return c.E
    end
    E, _ = zubov_egrad(D, P)
    c.P = Matrix{Float64}(P)
    c.E = Matrix{Float64}(E)
    c.valid = true
    return c.E
end


# -----------------------------------------------------------------------------
# Method 1: logarithmic barrier with continuation in τ
# -----------------------------------------------------------------------------

function barrier_cost(D::ZubovData, P::AbstractMatrix, lo::Real, hi::Real, τ::Real)
    CA = cholesky(Symmetric(Matrix(P - lo * I)); check=false)
    issuccess(CA) || return Inf
    CB = cholesky(Symmetric(Matrix(hi * I - P)); check=false)
    issuccess(CB) || return Inf
    return zubov_cost(D, P) - τ * (logdet(CA) + logdet(CB))
end

function _barrier_inverses(P::AbstractMatrix, lo::Real, hi::Real)
    Ainv = _symm(Matrix(inv(Symmetric(Matrix(P - lo * I)))))
    Binv = _symm(Matrix(inv(Symmetric(Matrix(hi * I - P)))))
    return Ainv, Binv
end

function _lyapinf_barrier(D::ZubovData, P0::AbstractMatrix, lo::Real, hi::Real, M, options::LyapInfOptions)
    d = size(P0, 1)
    τ = float(options.barrier_tau0)
    P = Matrix{Float64}(P0)
    cache = _GradCache(d)
    gap = Inf
    outer = 0

    while true
        outer += 1
        τk = τ
        f = (M_, P_) -> barrier_cost(D, P_, lo, hi, τk)
        g = (M_, P_) -> begin
            E = _cached_egrad!(cache, D, P_)
            Ainv, Binv = _barrier_inverses(P_, lo, hi)
            _rgrad_spd(P_, _symm(E .- τk .* Ainv .+ τk .* Binv))
        end
        H = if options.manopt_use_hessian
            (M_, P_, U) -> begin
                E = _cached_egrad!(cache, D, P_)
                Ainv, Binv = _barrier_inverses(P_, lo, hi)
                Eτ = _symm(E .- τk .* Ainv .+ τk .* Binv)
                Hτ = zubov_ehess(D, U) .+ τk .* (Ainv * U * Ainv .+ Binv * U * Binv)
                _rhess_spd(P_, Eτ, _symm(Hτ), U)
            end
        else
            nothing
        end

        P = _symm(_run_manopt(M, f, g, H, P, options, options.manopt_max_iter))

        E, _ = zubov_egrad(D, P)
        gap = frank_wolfe_gap(E, P, lo, hi)
        if options.verbose
            λ = eigvals(Symmetric(P))
            @info "[LyapInf/Manopt barrier] outer $(outer): τ = $(τ), J = $(zubov_cost(D, P)), FW gap = $(gap), 2dτ = $(2d*τ), λ(P) ∈ [$(minimum(λ)), $(maximum(λ))]"
        end
        (gap <= options.manopt_gap_tol || τ <= options.barrier_tau_final) && break
        τ /= options.barrier_tau_factor
    end

    info = (method="barrier", gap=gap, tau=τ, suboptimality_bound=min(gap, 2d * τ),
            outer_iterations=outer, eigenvalues=eigvals(Symmetric(P)), lo=lo, hi=hi)
    return P, info
end


# -----------------------------------------------------------------------------
# Method 2: parametrization P(X) = lo I + (hi - lo) X (I + X)⁻¹, X ∈ Sym⁺⁺(d)
# -----------------------------------------------------------------------------

# Returns P(X) and R = (I + X)⁻¹.
function _param_P(X::AbstractMatrix, lo::Real, hi::Real)
    R = _symm(Matrix(inv(Symmetric(Matrix(X + I)))))
    P = Matrix{Float64}(lo * I + (hi - lo) * (I - R))
    return P, R
end

# Inverse map X = S (I - S)⁻¹ with S = (P - lo I)/(hi - lo); requires lo I ≺ P ≺ hi I.
function _param_X(P::AbstractMatrix, lo::Real, hi::Real)
    F = eigen(Symmetric(Matrix(P)))
    s = (F.values .- lo) ./ (hi - lo)
    @assert all(0 .< s .< 1) "The initial Gram matrix must lie strictly inside the eigenvalue interval."
    λ = s ./ (1 .- s)
    return _symm(F.vectors * Diagonal(λ) * F.vectors')
end

function _lyapinf_parametrized(D::ZubovData, P0::AbstractMatrix, lo::Real, hi::Real, M, options::LyapInfOptions)
    c = hi - lo
    X = _param_X(P0, lo, hi)

    f = (M_, X_) -> zubov_cost(D, _param_P(X_, lo, hi)[1])

    # Euclidean gradient w.r.t. X: c R E R with E = ∇J(P(X)), R = (I + X)⁻¹
    egrad_X = X_ -> begin
        P_, R = _param_P(X_, lo, hi)
        E, _ = zubov_egrad(D, P_)
        return _symm(c .* (R * E * R)), E, R
    end

    g = (M_, X_) -> _rgrad_spd(X_, egrad_X(X_)[1])

    # Euclidean Hessian w.r.t. X in direction Ξ:
    #   c [ R ∇²J[c RΞR] R  -  RΞR E R  -  R E RΞR ]
    H = if options.manopt_use_hessian
        (M_, X_, Ξ) -> begin
            GX, E, R = egrad_X(X_)
            RΞR = R * Ξ * R
            HJ = zubov_ehess(D, c .* RΞR)
            HX = c .* (R * HJ * R .- RΞR * E * R .- R * E * RΞR)
            _rhess_spd(X_, GX, _symm(HX), Ξ)
        end
    else
        nothing
    end

    total = 0
    gap = Inf
    stalled = false
    chunk = max(1, options.manopt_chunk)
    while total < options.manopt_max_iter
        X = _symm(_run_manopt(M, f, g, H, X, options, chunk))
        total += chunk
        P, _ = _param_P(X, lo, hi)
        E, _ = zubov_egrad(D, P)
        gap = frank_wolfe_gap(E, P, lo, hi)
        if options.verbose
            λ = eigvals(Symmetric(P))
            @info "[LyapInf/Manopt parametrized] iter ≤ $(total): J = $(zubov_cost(D, P)), FW gap = $(gap), λ(P) ∈ [$(minimum(λ)), $(maximum(λ))]"
        end
        gap <= options.manopt_gap_tol && break
        # Riemannian gradient vanishes near an active bound (sigmoid saturation)
        # even if the Frank–Wolfe gap does not: detect the stall and stop.
        if _spd_norm(X, g(M, X)) < options.manopt_grad_tol
            stalled = true
            @warn "LyapInf/Manopt parametrized: Riemannian gradient below tolerance but Frank–Wolfe gap = $(gap) > $(options.manopt_gap_tol). A bound of the eigenvalue interval is active at the optimum; the returned P is strictly feasible and close to the boundary. Use the barrier method for a tighter boundary solution."
            break
        end
    end

    P, _ = _param_P(X, lo, hi)
    info = (method="parametrized", gap=gap, suboptimality_bound=gap, iterations=total,
            stalled_at_bound=stalled, eigenvalues=eigvals(Symmetric(P)),
            eigenvalues_X=eigvals(Symmetric(X)), lo=lo, hi=hi)
    return P, info
end


# -----------------------------------------------------------------------------
# Public entry point
# -----------------------------------------------------------------------------

"""
    optimize_lyapunov_manopt(X, Xdot, Q, options; Pi=nothing) → P, cost, info

Solve the LyapInf problem

```
minimize    (1/K) Σ_k r_k(P)²,   r_k(P) = ż_k'Pz_k + z_k'Pż_k + h_k (1 - z_k'Pz_k)
subject to  α I ⪯ P ⪯ ((1 - α)/ν) I
```

by optimization on the manifold of symmetric positive definite matrices
(Manopt.jl, affine-invariant metric), using either a logarithmic barrier with
continuation (`options.manopt_method = "barrier"`) or the parametrization
`P(X) = αI + ((1-α)/ν - α) X(I + X)⁻¹`, `X ≻ 0`, in a single solve
(`options.manopt_method = "parametrized"`). See the file header for details.

The eigenvalue interval presumes unit-ball scaled data (`‖x_k‖ ≤ 1`); scale
the data before calling.

# Arguments
- `X::AbstractArray{T}`: state data (N × K)
- `Xdot::AbstractArray{T}`: state derivative data (N × K)
- `Q::AbstractArray{T}`: auxiliary matrix, h(s) = s'Qs
- `options::LyapInfOptions`: options (`manopt_*`, `barrier_*`, `α`, `polynomial_order`)
- `Pi`: initial Gram matrix (d × d, or N × N placed in the leading block; optional).
  It is clipped strictly into the interval before use.

# Output
- `P::Matrix`: Gram matrix, strictly inside the eigenvalue interval
- `cost::Real`: `J(P)` (mean-squared Zubov residual, no barrier term)
- `info::NamedTuple`: Frank–Wolfe gap (an upper bound on `J(P) - J*`),
  eigenvalues of `P`, and method-specific diagnostics
"""
function optimize_lyapunov_manopt(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray{T},
        options::LyapInfOptions; Pi=nothing) where {T<:Real}
    n, K = size(X)
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."
    @assert options.optimize_PandQ != "joint" "The Manopt solvers optimize P for a fixed Q only."
    ν = options.polynomial_order ÷ 2

    D = ZubovData(X, Xdot, Q, ν)
    d = size(D.Z, 1)
    lo, hi = interval_bounds(options, ν)
    P0 = initial_gram(Pi, n, d, lo, hi; margin=options.manopt_init_margin)
    M = SymmetricPositiveDefinite(d)

    P, info = if options.manopt_method == "barrier"
        _lyapinf_barrier(D, P0, lo, hi, M, options)
    else
        _lyapinf_parametrized(D, P0, lo, hi, M, options)
    end

    return P, zubov_cost(D, P), info
end
