export PolynomialDynamics, ray_maxlevel

# =============================================================================
# Ray sampling estimate of the largest admissible level c*
#
# Every x in the unit ball minus the origin is t·u with a direction u on the
# unit sphere and t in (0, 1], so the first term of the paper's c* is
#
#     inf_u φ(u),    φ(u) := min{ V(t u) : t ∈ (0,1],  Vdot(t u) ≥ 0 }   (min ∅ = ∞),
#
# with no assumption on the shape of the sublevel sets (for p ≥ 2 they need
# not be star-shaped, so ALL bad points on a ray are considered, not the
# first crossing).  Along a ray both functions are explicit in t because the
# basis blocks are homogeneous, z_k(t u) = t^k z_k(u), J_{z_k}(t u) = t^{k-1} J_{z_k}(u):
#
#     V(t u)    = Σ_{m=2}^{2p}       v_m(u) t^m,     v_m = Σ_{k+l=m}     z_l' P_lk z_k
#     Vdot(t u) = 2 Σ_{q=2}^{2p-1+M} w_q(u) t^q,     w_q = Σ_{l+k-1+m=q} z_l' P_lk (J_{z_k}(u) f_m(u))
#
# for a polynomial vector field f = Σ_{m=1}^M f_m with f_m homogeneous of
# degree m.  J_{z_k}(u) f_m(u) is the product rule of the training data
# (`sos_basis_snapshots(U, f_m(U), p)`), so the assembly is vectorized over a
# batch of directions.  φ(u) is then a one-dimensional problem solved exactly
# from the real roots of the two polynomials.  For a black-box f the ray is
# scanned on a grid in t and sign changes are refined by bisection.
#
# Output: ĉ = min over sampled (and refined) directions of φ, together with a
# witness x̂ = t̂ û with V(x̂) = ĉ and Vdot(x̂) ≥ 0, so ĉ ≥ inf φ ≥ c* (first
# term).  Guarantee (scenario bound on directions): with n_u i.i.d. uniform
# directions, Pr[ σ{u : φ(u) < ĉ} > η ] ≤ (1-η)^{n_u}, σ the normalized surface
# measure; with confidence 1-β, σ{φ < ĉ} ≤ ln(1/β)/n_u, independent of n.
# =============================================================================


# -----------------------------------------------------------------------------
# Polynomial vector fields  f(x) = Σ_m ops[m] · x^{⊗m}  (or unique powers)
# -----------------------------------------------------------------------------

"""
    PolynomialDynamics(ops)

Polynomial vector field `f(x) = Σ_{m=1}^{M} ops[m] · x^{⊗m}` given by its
homogeneous operators. `ops[m]` has `n` rows and either `n^m` columns
(redundant Kronecker power) or `binomial(n+m-1, m)` columns (unique monomials,
as in UniqueKronecker.jl and LiftAndLearn.jl); the convention is inferred from
the column count. An absent degree is given as an empty matrix.

The object is callable: `D(U)` evaluates `f` at the columns of `U`, `D(u)` at
a single vector.
"""
struct PolynomialDynamics{T<:Real}
    n::Int
    ops::Vector{Matrix{T}}
end

function PolynomialDynamics(ops::AbstractVector{<:AbstractMatrix})
    @assert !isempty(ops) "At least the linear operator must be given."
    n = size(ops[1], 1)
    for (m, op) in enumerate(ops)
        isempty(op) && continue
        @assert size(op, 1) == n "All operators must have n = $(n) rows."
        @assert size(op, 2) in (n^m, binomial(n + m - 1, m)) "The operator of degree $(m) must have n^m = $(n^m) or binomial(n+m-1,m) = $(binomial(n+m-1,m)) columns."
    end
    T = promote_type(Float64, (eltype(op) for op in ops)...)
    return PolynomialDynamics{T}(n, [Matrix{T}(op) for op in ops])
end

Base.length(D::PolynomialDynamics) = length(D.ops)   # highest degree M

# homogeneous piece of degree m at the columns of U (n × B)
function _homogeneous_term(D::PolynomialDynamics{T}, m::Int, U::AbstractMatrix) where {T}
    op = D.ops[m]
    n, B = size(U)
    isempty(op) && return zeros(T, n, B)
    if m == 1
        return op * U
    elseif size(op, 2) == n^m
        return op * kron_snapshot_matrix(U, m)
    else
        return op * unique_kron_snapshot_matrix(U, m)
    end
end

(D::PolynomialDynamics)(U::AbstractMatrix) = sum(_homogeneous_term(D, m, U) for m in 1:length(D))
(D::PolynomialDynamics)(u::AbstractVector) = vec(D(reshape(u, :, 1)))


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

# index ranges of the blocks z_1, …, z_p in the (unique-monomial) basis vector
function _basis_block_ranges(n::Int, p::Int)
    sizes = [k == 1 ? n : binomial(n + k - 1, k) for k in 1:p]
    starts = cumsum([1; sizes[1:end-1]])
    return [starts[k]:(starts[k] + sizes[k] - 1) for k in 1:p]
end

# B i.i.d. uniform directions on the unit sphere, as columns
function _uniform_directions(n::Int, B::Int, rng)
    G = rng === nothing ? randn(n, B) : randn(rng, n, B)
    return G ./ sqrt.(sum(abs2, G, dims=1))
end

# real roots in (lo, hi) of the polynomial with coefficients c[1] + c[2] t + …
function _real_roots_in(c::AbstractVector{T}, lo::Real, hi::Real; rtol::Real=1e-10) where {T<:Real}
    scale = maximum(abs, c)
    scale == 0 && return T[]
    deg = length(c) - 1
    while deg > 0 && abs(c[deg+1]) <= rtol * scale
        deg -= 1
    end
    deg == 0 && return T[]
    if deg == 1
        r = -c[1] / c[2]
        return (lo < r < hi) ? [r] : T[]
    end
    a = c[1:deg+1] ./ c[deg+1]                 # monic
    C = zeros(T, deg, deg)                     # companion matrix
    @inbounds for i in 2:deg
        C[i, i-1] = one(T)
    end
    @inbounds for i in 1:deg
        C[i, deg] = -a[i]
    end
    ev = eigvals(C)
    out = T[]
    for λ in ev
        abs(imag(λ)) <= 1e-7 * (1 + abs(real(λ))) || continue
        r = real(λ)
        # two Newton polishes on the original polynomial
        for _ in 1:2
            pr = evalpoly(r, c)
            dpr = evalpoly(r, [k * c[k+1] for k in 1:deg])
            dpr == 0 && break
            r -= pr / dpr
        end
        lo < r < hi && push!(out, r)
    end
    sort!(out)
    # merge numerically coincident roots
    k = 1
    while k < length(out)
        if out[k+1] - out[k] <= 1e-10 * (1 + abs(out[k]))
            deleteat!(out, k + 1)
        else
            k += 1
        end
    end
    return out
end


# -----------------------------------------------------------------------------
# Polynomial branch: coefficients of V(t u) and Vdot(t u) for a batch of directions
# -----------------------------------------------------------------------------

# Returns Vc ((2p+1) × B, row q+1 ↔ t^q) and Wc ((2p+M) × B, row q+1 ↔ t^q)
# with V(t u) = Σ_q Vc[q+1] t^q and Vdot(t u) = Σ_q Wc[q+1] t^q (factor 2 included).
function _ray_polynomials(P::Matrix{T}, p::Int, D::PolynomialDynamics, U::AbstractMatrix{T}) where {T}
    n, B = size(U)
    M = length(D)
    ranges = _basis_block_ranges(n, p)
    Z, _ = sos_basis_snapshots(U, U, p)
    Vc = zeros(T, 2p + 1, B)
    Wc = zeros(T, 2p + M, B)
    PZ = Matrix{T}(undef, 0, 0)
    for l in 1:p, k in 1:p
        Plk = P[ranges[l], ranges[k]]
        PZ = Plk * Z[ranges[k], :]
        Vc[l + k + 1, :] .+= vec(sum(Z[ranges[l], :] .* PZ, dims=1))
    end
    for m in 1:M
        isempty(D.ops[m]) && continue
        Fm = _homogeneous_term(D, m, U)
        _, Zdm = sos_basis_snapshots(U, Matrix{T}(Fm), p)
        for l in 1:p, k in 1:p
            PZd = P[ranges[l], ranges[k]] * Zdm[ranges[k], :]
            Wc[l + k - 1 + m + 1, :] .+= 2 .* vec(sum(Z[ranges[l], :] .* PZd, dims=1))
        end
    end
    return Vc, Wc
end

# φ for one direction from its two coefficient vectors; returns (φ, t̂)
function _phi_polynomial(Vc::AbstractVector{T}, Wc::AbstractVector{T}) where {T}
    # Vdot(t) = t^2 ŵ(t); the factor t^2 carries no sign information on (0, 1]
    ŵ = Wc[3:end]
    roots = _real_roots_in(ŵ, zero(T), one(T))
    bps = vcat(zero(T), roots, one(T))
    dV = [k * Vc[k+1] for k in 1:length(Vc)-1]          # V'(t) coefficients
    best = T(Inf)
    tbest = T(NaN)
    @inbounds for i in 1:length(bps)-1
        α, β = bps[i], bps[i+1]
        β - α <= 0 && continue
        evalpoly((α + β) / 2, ŵ) >= 0 || continue      # bad interval [α, β]
        if α == 0
            return zero(T), zero(T)                     # decrease fails arbitrarily close to the origin
        end
        cands = _real_roots_in(dV, α, β)
        push!(cands, α, β)
        for t in cands
            v = evalpoly(t, Vc)
            if v < best
                best = v
                tbest = t
            end
        end
    end
    return best, tbest
end

# φ for a batch (polynomial branch); also returns V(u) on the sphere (t = 1)
function _phi_batch_polynomial(P::Matrix{T}, p::Int, D::PolynomialDynamics, U::Matrix{T}; threaded::Bool) where {T}
    Vc, Wc = _ray_polynomials(P, p, D, U)
    B = size(U, 2)
    φ = Vector{T}(undef, B)
    th = Vector{T}(undef, B)
    if threaded
        Threads.@threads for b in 1:B
            φ[b], th[b] = _phi_polynomial(view(Vc, :, b), view(Wc, :, b))
        end
    else
        for b in 1:B
            φ[b], th[b] = _phi_polynomial(view(Vc, :, b), view(Wc, :, b))
        end
    end
    cap = vec(sum(Vc, dims=1))
    return φ, th, cap
end


# -----------------------------------------------------------------------------
# Black-box branch: grid in t along each ray, bisection on sign changes
# -----------------------------------------------------------------------------

function _V_Vdot_at(P::Matrix{T}, p::Int, X::Matrix{T}, F::Matrix{T}) where {T}
    Z, Zd = sos_basis_snapshots(X, F, p)
    PZ = P * Z
    V = vec(sum(Z .* PZ, dims=1))
    Vd = 2 .* vec(sum(Zd .* PZ, dims=1))
    return V, Vd
end

function _phi_batch_blackbox(P::Matrix{T}, p::Int, f, U::Matrix{T}, tgrid::Vector{T}, nbisect::Int;
        batched::Bool, threaded::Bool) where {T}
    n, B = size(U)
    K = length(tgrid)
    # all grid points, column (b-1)K + i  ↔  t_i u_b
    X = Matrix{T}(undef, n, B * K)
    @inbounds for b in 1:B, i in 1:K
        col = (b - 1) * K + i
        for r in 1:n
            X[r, col] = tgrid[i] * U[r, b]
        end
    end
    F = _evaluate_dynamics(f, X; batched=batched, threaded=threaded)
    V, Vd = _V_Vdot_at(P, p, X, F)
    V = reshape(V, K, B)
    Vd = reshape(Vd, K, B)

    φ = fill(T(Inf), B)
    th = fill(T(NaN), B)
    cross_b = Int[]
    cross_i = Int[]
    @inbounds for b in 1:B
        for i in 1:K
            if Vd[i, b] >= 0 && V[i, b] < φ[b]
                φ[b] = V[i, b]
                th[b] = tgrid[i]
            end
        end
        for i in 1:K-1
            if (Vd[i, b] >= 0) != (Vd[i+1, b] >= 0)
                push!(cross_b, b)
                push!(cross_i, i)
            end
        end
    end
    cap = V[K, :]                                  # tgrid[end] == 1

    # refine every sign change by bisection, all crossings of the batch at once
    if !isempty(cross_b) && nbisect > 0
        lo = T[tgrid[i] for i in cross_i]
        hi = T[tgrid[i+1] for i in cross_i]
        lo_bad = Bool[Vd[cross_i[j], cross_b[j]] >= 0 for j in eachindex(cross_b)]
        Ub = U[:, cross_b]
        for _ in 1:nbisect
            mid = (lo .+ hi) ./ 2
            Xm = Ub .* mid'
            Fm = _evaluate_dynamics(f, Xm; batched=batched, threaded=threaded)
            Vm, Vdm = _V_Vdot_at(P, p, Xm, Fm)
            @inbounds for j in eachindex(cross_b)
                b = cross_b[j]
                bad = Vdm[j] >= 0
                if bad && Vm[j] < φ[b]
                    φ[b] = Vm[j]
                    th[b] = mid[j]
                end
                if bad == lo_bad[j]
                    lo[j] = mid[j]
                else
                    hi[j] = mid[j]
                end
            end
        end
    end
    return φ, th, cap
end


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------

"""
    ray_maxlevel(P, dynamics, n; kwargs...) → NamedTuple

Ray sampling estimate of the largest admissible level `c*` of the SOS Lyapunov
function `V(x) = z(x)'Pz(x)` on the unit ball (scaled coordinates). Directions
`u` are drawn uniformly on the unit sphere; along each ray the smallest value of
`V` at a point where `Vdot ≥ 0` is computed exactly (polynomial dynamics) or
from a grid in `t` with bisection (black-box dynamics); the best directions are
refined by adaptive random search on the sphere.

# Arguments
- `P`: Gram matrix (d × d); the basis order `p` is recovered from `d` and `n`
- `dynamics`: a [`PolynomialDynamics`](@ref), or a callable `f(x::AbstractVector)`
  (with `batched=true`, `f(X::AbstractMatrix)` acting column-wise)
- `n`: state dimension

# Keyword arguments
- `n_directions=10_000`, `batch=1_000`: number of sampled directions and batch size
- `refine=20`, `refine_batch=64`, `refine_rounds=40`, `sigma0=0.2`, `sigma_min=1e-7`:
  local refinement of the `refine` best directions by perturbation on the sphere
- `K=64`, `tmin=1e-3`, `nbisect=30`: grid and bisection depth for black-box dynamics
- `batched=false`, `threaded=true`: evaluation of a black-box `f`
- `beta=1e-6`: confidence parameter for the reported guarantee
- `rng=nothing`: random number generator
- `return_phi=false`: also return the sampled values `φ(u_j)`

# Returns
`(c_hat, c_level, c_cap_sampled, c_cap_lower, x_hat, u_hat, t_hat, p,
n_directions, eta, beta, n_refined, phi)` where
- `c_hat = min_j φ(u_j)` after refinement, an upper bound on the first term of `c*`,
  attained at the witness `x_hat = t_hat * u_hat` (`c_hat = Inf` if no direction
  showed a failure of the decrease condition; `c_hat = 0` if it fails arbitrarily
  close to the origin along some ray);
- `c_cap_lower = λ_min(P) ≤ min_{‖x‖=1} V(x)` (equality for `p = 1`) and
  `c_cap_sampled = min_j V(u_j)`, an upper bound;
- `c_level = min(c_hat, c_cap_lower)`, the level for which `Ω_c ⊂ B` is guaranteed;
- `eta = log(1/beta)/n_directions`: with confidence `1-beta`, the fraction of the
  sphere along whose directions the decrease condition fails below `c_hat` is at
  most `eta` (scenario bound; refinement only lowers `c_hat` and preserves it).
"""
function ray_maxlevel(P::AbstractMatrix, dynamics, n::Int;
        n_directions::Int=10_000, batch::Int=1_000,
        refine::Int=20, refine_batch::Int=64, refine_rounds::Int=40, sigma0::Real=0.2, sigma_min::Real=1e-7,
        K::Int=64, tmin::Real=1e-3, nbisect::Int=30,
        batched::Bool=false, threaded::Bool=true, beta::Real=1e-6, rng=nothing, return_phi::Bool=false)
    T = Float64
    d = size(P, 1)
    @assert size(P, 2) == d "P must be square."
    p = sos_basis_order(n, d)
    Pm = Matrix{T}(Symmetric(Matrix{T}(P)))
    tgrid = collect(T, range(T(tmin), one(T), length=K))
    tgrid[end] = one(T)

    evaluate = if dynamics isa PolynomialDynamics
        @assert dynamics.n == n "PolynomialDynamics has n = $(dynamics.n), expected $(n)."
        U -> _phi_batch_polynomial(Pm, p, dynamics, U; threaded=threaded)
    else
        U -> _phi_batch_blackbox(Pm, p, dynamics, U, tgrid, nbisect; batched=batched, threaded=threaded)
    end

    # ---- sampling stage
    c_hat = T(Inf)
    u_hat = zeros(T, n)
    t_hat = T(NaN)
    cap_min = T(Inf)
    cand_phi = T[]                       # best candidates for refinement
    cand_t = T[]
    cand_u = Vector{Vector{T}}()
    phis = return_phi ? T[] : nothing
    done = 0
    while done < n_directions
        B = min(batch, n_directions - done)
        U = _uniform_directions(n, B, rng)
        φ, th, cap = evaluate(U)
        cap_min = min(cap_min, minimum(cap))
        return_phi && append!(phis, φ)
        # merge candidates
        order = sortperm(φ)
        for b in order[1:min(refine, B)]
            isfinite(φ[b]) || break
            push!(cand_phi, φ[b]); push!(cand_t, th[b]); push!(cand_u, U[:, b])
        end
        if length(cand_phi) > refine
            keep = sortperm(cand_phi)[1:refine]
            cand_phi = cand_phi[keep]; cand_t = cand_t[keep]; cand_u = cand_u[keep]
        end
        done += B
    end
    if !isempty(cand_phi)
        j = argmin(cand_phi)
        c_hat, t_hat, u_hat = cand_phi[j], cand_t[j], cand_u[j]
    end

    # ---- refinement stage: adaptive random search on the sphere from each candidate
    n_refined = 0
    for j in eachindex(cand_phi)
        u = cand_u[j]
        φu, tu = cand_phi[j], cand_t[j]
        s = T(sigma0)
        rounds = 0
        while s > sigma_min && rounds < refine_rounds
            rounds += 1
            Ξ = rng === nothing ? randn(T, n, refine_batch) : randn(rng, T, n, refine_batch)
            Uc = u .+ s .* Ξ
            Uc ./= sqrt.(sum(abs2, Uc, dims=1))
            φc, thc, capc = evaluate(Uc)
            cap_min = min(cap_min, minimum(capc))
            m, b = findmin(φc)
            if m < φu
                φu, tu = m, thc[b]
                u = Uc[:, b]
            else
                s /= 2
            end
        end
        n_refined += 1
        if φu < c_hat
            c_hat, t_hat, u_hat = φu, tu, u
        end
    end

    λmin = eigmin(Symmetric(Pm))
    x_hat = isfinite(c_hat) ? t_hat .* u_hat : fill(T(NaN), n)
    eta = log(1 / beta) / n_directions

    return (c_hat=c_hat, c_level=min(c_hat, λmin), c_cap_sampled=cap_min, c_cap_lower=λmin,
            x_hat=x_hat, u_hat=u_hat, t_hat=t_hat, p=p, n_directions=n_directions,
            eta=eta, beta=beta, n_refined=n_refined, phi=phis)
end
