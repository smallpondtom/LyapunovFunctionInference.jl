export CertificateGrid, certify_level, certificate_constants, estimate_lipschitz_constant

# =============================================================================
# Sampling-based certificate of a stability region estimate
# (paper: Theorem "Certified stability region estimate" and Algorithm
#  "Certified level by grid sampling", Section "Estimating and certifying the
#  stability region").
#
# Setting (scaled coordinates): domain of interest D = closed unit ball,
# V(x) = z(x)'Pz(x) with z the SOS monomial basis of order p (V of degree 2p),
# g(x) = ∇V(x)'f(x) the true decrease, f(0) = 0 and f Lipschitz on D with
# constant L_f, and a radius r with B_r ⊂ stability region.
#
# With G1 ≥ sup_D‖∇V‖, G2 ≥ sup_D‖∇²V‖ and L_g = L_f (G1 + G2), g is
# L_g-Lipschitz on D.  A cell-centered grid of m intervals per axis on
# [-1, 1]^n has spacing s = 2/m and covering radius δ = s√n/2: every point of
# the cube is within δ of a node.  The level c is certified if every node y
# with ‖y‖ ≥ r - δ and V(y) ≤ c + G1 δ satisfies g(y) < -L_g δ, and
#
#     c_lo := max_{‖x‖≤r} V  <  c  <  c_hi := min_{‖x‖=1-δ} V.
#
# The upper cap uses the sphere of radius 1 - δ (not 1 as in the draft of the
# paper) so that Ω_c ⊂ B_{1-δ} and every covering node lies inside D, where the
# Lipschitz bound holds.  Both c_lo and c_hi are replaced by the rigorous
# bounds λ_max(P) Σ_{k≤p} r^{2k} and λ_min(P)(1-δ)², exact for p = 1.
#
# The largest certifiable level on the grid is obtained without bisection:
# sort the tested nodes by V; the first node (in that order) whose margin
# fails, with value V_viol, caps the level at V_viol - G1 δ.
#
# Cost: the expensive part is f at the grid nodes, which does not depend on
# P, γ or the ansatz.  `CertificateGrid` evaluates and stores f(y) once;
# `certify_level(P, grid; ...)` then costs O(N d²) per Gram matrix.
# =============================================================================


"""
    CertificateGrid(f, n, m; batched=false, threaded=true, T=Float64)

Cell-centered grid with `m` intervals per axis on `[-1, 1]^n`, restricted to
the nodes in the closed unit ball, with the dynamics `f` evaluated and stored
at every node.  Spacing `s = 2/m`, covering radius `δ = s√n/2`.

- `f(x::AbstractVector) -> AbstractVector` (default), or, with `batched=true`,
  `f(X::AbstractMatrix) -> AbstractMatrix` acting column-wise.
- `threaded=true` evaluates `f` with `Threads.@threads` (requires `f` to be
  thread-safe).

Fields: `n`, `m`, `s`, `δ`, `Y` (n × N nodes), `F` (n × N values `f(Y)`),
`norms` (‖y‖ for each node).  `length(grid)` is the number of nodes `N`.
"""
struct CertificateGrid{T<:AbstractFloat}
    n::Int
    m::Int
    s::T
    δ::T
    Y::Matrix{T}
    F::Matrix{T}
    norms::Vector{T}
end

Base.length(G::CertificateGrid) = size(G.Y, 2)
Base.show(io::IO, G::CertificateGrid{T}) where {T} =
    print(io, "CertificateGrid{$T}(n=$(G.n), m=$(G.m), s=$(G.s), δ=$(G.δ), nodes=$(length(G)))")

function CertificateGrid(f, n::Int, m::Int; batched::Bool=false, threaded::Bool=true, T::Type{<:AbstractFloat}=Float64)
    @assert n ≥ 1 && m ≥ 1 "Need n ≥ 1 and m ≥ 1."
    Y, norms, s = _ball_grid_nodes(n, m, T)
    F = _evaluate_dynamics(f, Y; batched=batched, threaded=threaded)
    δ = s * sqrt(T(n)) / 2
    return CertificateGrid{T}(n, m, s, δ, Y, F, norms)
end

"""
    grid_intervals_for_spacing(s) → m

Number of intervals per axis giving a spacing of at most `s` on `[-1, 1]`.
"""
grid_intervals_for_spacing(s::Real) = ceil(Int, 2 / s)


# -----------------------------------------------------------------------------
# Grid nodes in the unit ball
# -----------------------------------------------------------------------------

# Two passes over the m^n cell centers: count the nodes with ‖y‖ ≤ 1, then
# fill.  Only per-axis coordinates and their squares are precomputed; the
# norm is accumulated from them so no temporary vectors are allocated.
function _ball_grid_nodes(n::Int, m::Int, ::Type{T}) where {T<:AbstractFloat}
    s = T(2) / m
    coords = T[-one(T) + s / 2 + s * (i - 1) for i in 1:m]
    coords2 = coords .^ 2
    dims = ntuple(_ -> m, n)
    cart = CartesianIndices(dims)

    count = 0
    @inbounds for I in cart
        r2 = zero(T)
        for i in 1:n
            r2 += coords2[I[i]]
        end
        count += (r2 ≤ one(T))
    end

    Y = Matrix{T}(undef, n, count)
    norms = Vector{T}(undef, count)
    k = 0
    @inbounds for I in cart
        r2 = zero(T)
        for i in 1:n
            r2 += coords2[I[i]]
        end
        if r2 ≤ one(T)
            k += 1
            for i in 1:n
                Y[i, k] = coords[I[i]]
            end
            norms[k] = sqrt(r2)
        end
    end
    return Y, norms, s
end

# Split 1:N into consecutive ranges of at most `chunk` elements.
function _chunks(N::Int, chunk::Int)
    chunk = max(1, chunk)
    return [i:min(i + chunk - 1, N) for i in 1:chunk:N]
end


# -----------------------------------------------------------------------------
# Dynamics at the nodes
# -----------------------------------------------------------------------------

function _evaluate_dynamics(f, Y::Matrix{T}; batched::Bool=false, threaded::Bool=true, chunk::Int=10_000) where {T}
    n, N = size(Y)
    F = Matrix{T}(undef, n, N)
    if batched
        ranges = _chunks(N, chunk)
        if threaded
            Threads.@threads for rng in ranges
                F[:, rng] .= f(view(Y, :, rng))
            end
        else
            for rng in ranges
                F[:, rng] .= f(view(Y, :, rng))
            end
        end
    else
        if threaded
            Threads.@threads for j in 1:N
                F[:, j] .= f(view(Y, :, j))
            end
        else
            for j in 1:N
                F[:, j] .= f(view(Y, :, j))
            end
        end
    end
    return F
end


# -----------------------------------------------------------------------------
# V and g = ∇V'f at the nodes, vectorized through the basis snapshots:
#   V(y) = z'Pz,   g(y) = ∇V(y)'f(y) = 2 z(y)'P ż(y, f(y)),
# with ż assembled by the same product rule as the training data, so no
# Jacobians of the basis are formed.
# -----------------------------------------------------------------------------

function _level_and_decrease(P::AbstractMatrix{T}, Y::AbstractMatrix{T}, F::AbstractMatrix{T}, ν::Int;
        chunk::Int=100_000, threaded::Bool=true) where {T}
    N = size(Y, 2)
    Vv = Vector{T}(undef, N)
    gv = Vector{T}(undef, N)
    Pm = Matrix{T}(Symmetric(Matrix(P)))

    work = rng -> begin
        Z, Zdot = sos_basis_snapshots(Y[:, rng], F[:, rng], ν)
        PZ = Pm * Z
        d = size(Z, 1)
        @inbounds for (jj, j) in enumerate(rng)
            v = zero(T)
            g = zero(T)
            for i in 1:d
                v += Z[i, jj] * PZ[i, jj]
                g += Zdot[i, jj] * PZ[i, jj]
            end
            Vv[j] = v
            gv[j] = 2g
        end
        nothing
    end

    ranges = _chunks(N, chunk)
    if threaded
        Threads.@threads for rng in ranges
            work(rng)
        end
    else
        foreach(work, ranges)
    end
    return Vv, gv
end


# -----------------------------------------------------------------------------
# Constants G1 ≥ sup_D ‖∇V‖ and G2 ≥ sup_D ‖∇²V‖
# -----------------------------------------------------------------------------

# All exponent vectors α ∈ ℕ^n with 1 ≤ |α| ≤ p (the distinct monomials of z).
function _monomial_exponents(n::Int, p::Int)
    out = Vector{Vector{Int}}()
    sizehint!(out, binomial(n + p, p) - 1)
    α = zeros(Int, n)
    function rec!(i, remaining)
        if i == n
            α[n] = remaining
            push!(out, copy(α))
        else
            for a in 0:remaining
                α[i] = a
                rec!(i + 1, remaining - a)
            end
        end
        return nothing
    end
    for k in 1:p
        rec!(1, k)
    end
    return out
end

"""
    certificate_constants(P, n) → (G1, G2, p, λmax, λmin)

Explicit bounds on the unit ball for `V(x) = z(x)'Pz(x)` with `z` the SOS
basis of order `p` (recovered from `size(P, 1)`):

    G1 ≥ sup_D ‖∇V‖,   G2 ≥ sup_D ‖∇²V‖.

For `p = 1`, `G1 = G2 = 2 λ_max(P)` (exact).  For `p ≥ 2`, with
`∇V = 2 J_z'Pz` and `∇²V = 2 J_z'P J_z + 2 Σ_k (Pz)_k ∇²z_k`, the bounds use
`‖z‖² ≤ p`, `‖J_z‖ ≤ min( (Σ_k k²)^{1/2}, ‖J_z‖_F )` and the Frobenius norms
of the monomial Jacobian and Hessians evaluated from the exponent vectors
(every |x^α| ≤ 1 on the ball).
"""
function certificate_constants(P::AbstractMatrix, n::Int)
    d = size(P, 1)
    @assert size(P, 2) == d "P must be square."
    p = sos_basis_order(n, d)
    λ = eigvals(Symmetric(Matrix{Float64}(P)))
    λmax = maximum(λ)
    λmin = minimum(λ)
    if p == 1
        return (G1=2λmax, G2=2λmax, p=1, λmax=λmax, λmin=λmin)
    end
    SJ = 0.0   # Σ_α Σ_i α_i²                 ≥ ‖J_z‖_F² on the ball
    SH = 0.0   # Σ_α Σ_{i,j} (α_i (α_j - δ_ij))²  ≥ Σ_k ‖∇²z_k‖_F² on the ball
    for α in _monomial_exponents(n, p)
        SJ += sum(abs2, α)
        for i in 1:n, j in 1:n
            SH += (α[i] * (α[j] - (i == j)))^2
        end
    end
    boundJ = min(sqrt(sum(k^2 for k in 1:p)), sqrt(SJ))
    G1 = 2λmax * sqrt(p) * boundJ
    G2 = 2λmax * (boundJ^2 + sqrt(p) * sqrt(SH))
    return (G1=G1, G2=G2, p=p, λmax=λmax, λmin=λmin)
end


# -----------------------------------------------------------------------------
# Certification
# -----------------------------------------------------------------------------

"""
    certify_level(P, grid::CertificateGrid; L_f, r, kwargs...) → NamedTuple

Largest level `c` certified on `grid` for `V(x) = z(x)'Pz(x)` under the
assumptions that `f(0) = 0`, `f` is `L_f`-Lipschitz on the unit ball, and the
ball of radius `r` lies in the stability region.  If `certified` is true,
`Ω_c(V)` is positively invariant and contained in the stability region.

# Keyword arguments
- `L_f::Real`: Lipschitz constant of `f` on the unit ball (required)
- `r::Real`: local radius with `B_r ⊂` stability region (required); needs `0 < r < 1 - δ`
- `G1`, `G2`: override the bounds from [`certificate_constants`](@ref)
- `c_lo`: override `max_{‖x‖≤r} V` (default `λ_max(P) Σ_{k=1}^p r^{2k}`, exact for `p = 1`)
- `c_hi`: override `min_{‖x‖=1-δ} V` (default `λ_min(P)(1-δ)²`, exact for `p = 1`)
- `chunk=100_000`, `threaded=true`: evaluation of `V`, `g` at the nodes
- `strict=1e-10`: relative margin keeping the strict inequalities of the theorem

# Returns
`(c, certified, c_lo, c_hi, G1, G2, L_g, δ, s, threshold, n_nodes, n_tested,
limiting, violation, max_g_in_level)` where `threshold = -L_g δ`, `limiting`
is `:domain` (capped by `c_hi`), `:decrease` (capped by a node failing the
margin test) or `:none` (not certified), and `violation` is the capping node
`(V, g, y)` or `nothing`.  `c` is `NaN` when `certified` is false.
"""
function certify_level(P::AbstractMatrix, G::CertificateGrid{T};
        L_f::Real, r::Real,
        G1::Union{Nothing,Real}=nothing, G2::Union{Nothing,Real}=nothing,
        c_lo::Union{Nothing,Real}=nothing, c_hi::Union{Nothing,Real}=nothing,
        chunk::Int=100_000, threaded::Bool=true, strict::Real=1e-10) where {T}

    n = G.n
    δ = G.δ
    @assert L_f > 0 "L_f must be positive."
    @assert 0 < r < 1 - δ "Need 0 < r < 1 - δ = $(1 - δ); refine the grid or reduce r."

    consts = certificate_constants(P, n)
    p = consts.p
    G1v = T(isnothing(G1) ? consts.G1 : G1)
    G2v = T(isnothing(G2) ? consts.G2 : G2)
    L_g = T(L_f) * (G1v + G2v)
    threshold = -L_g * δ
    c_lo_v = T(isnothing(c_lo) ? consts.λmax * sum(T(r)^(2k) for k in 1:p) : c_lo)
    c_hi_v = T(isnothing(c_hi) ? consts.λmin * (1 - δ)^2 : c_hi)

    # V and g at every node (f already stored in the grid)
    Vv, gv = _level_and_decrease(Matrix{T}(P), G.Y, G.F, p; chunk=chunk, threaded=threaded)

    # Nodes that can lie within δ of the annulus K_c for some c: ‖y‖ ≥ r - δ
    idx = findall(≥(T(r) - δ), G.norms)
    v = Vv[idx]
    g = gv[idx]
    perm = sortperm(v)

    # First node in increasing V whose margin fails caps the level.
    kviol = 0
    @inbounds for k in eachindex(perm)
        if g[perm[k]] ≥ threshold
            kviol = k
            break
        end
    end

    cap = c_hi_v * (1 - T(strict))
    limiting = :domain
    violation = nothing
    if kviol > 0
        jv = perm[kviol]
        Vviol = v[jv]
        c_from_decrease = Vviol - G1v * δ - T(strict) * (1 + abs(Vviol))
        if c_from_decrease < cap
            cap = c_from_decrease
            limiting = :decrease
        end
        violation = (V=Vviol, g=g[jv], y=copy(G.Y[:, idx[jv]]))
    end

    certified = cap > c_lo_v
    c = certified ? cap : T(NaN)
    if !certified
        limiting = :none
    end

    # Largest g among the nodes used by the certificate at the returned level
    max_g_in_level = if certified
        lim = c + G1v * δ
        mg = T(-Inf)
        @inbounds for k in eachindex(perm)
            jj = perm[k]
            v[jj] > lim && break
            mg = max(mg, g[jj])
        end
        mg
    else
        T(NaN)
    end

    return (c=c, certified=certified, c_lo=c_lo_v, c_hi=c_hi_v, G1=G1v, G2=G2v, L_g=L_g,
            δ=δ, s=G.s, threshold=threshold, n_nodes=length(G), n_tested=length(idx),
            limiting=limiting, violation=violation, max_g_in_level=max_g_in_level)
end

"""
    certify_level(P, f, n, m; L_f, r, batched=false, threaded=true, kwargs...)

Build the [`CertificateGrid`](@ref) with `m` intervals per axis and certify in
one call.  When several `P` (e.g., a sweep over γ) are to be certified on the
same grid, build the grid once and call `certify_level(P, grid; ...)`.
"""
function certify_level(P::AbstractMatrix, f, n::Int, m::Int; L_f::Real, r::Real,
        batched::Bool=false, threaded::Bool=true, kwargs...)
    G = CertificateGrid(f, n, m; batched=batched, threaded=threaded)
    return certify_level(P, G; L_f=L_f, r=r, threaded=threaded, kwargs...)
end


# -----------------------------------------------------------------------------
# Heuristic Lipschitz estimate (not a certificate)
# -----------------------------------------------------------------------------

"""
    estimate_lipschitz_constant(f, n; samples=5_000, h=1e-6, safety=1.5) → L̂_f

Heuristic estimate of a Lipschitz constant of `f` on the unit ball: the
largest spectral norm of a central finite-difference Jacobian over `samples`
points drawn uniformly from the ball, times `safety`.  This is NOT a bound;
Theorem "Certified stability region estimate" needs a true `L_f`.  Use it only
to size a grid or as a sanity check against a known constant.
"""
function estimate_lipschitz_constant(f, n::Int; samples::Int=5_000, h::Real=1e-6, safety::Real=1.5)
    Lmax = 0.0
    J = Matrix{Float64}(undef, n, n)
    xp = Vector{Float64}(undef, n)
    xm = Vector{Float64}(undef, n)
    for _ in 1:samples
        x = randn(n)
        x .*= rand()^(1 / n) / norm(x)
        for i in 1:n
            copyto!(xp, x); xp[i] += h
            copyto!(xm, x); xm[i] -= h
            J[:, i] .= (f(xp) .- f(xm)) ./ (2h)
        end
        Lmax = max(Lmax, opnorm(J))
    end
    return safety * Lmax
end
