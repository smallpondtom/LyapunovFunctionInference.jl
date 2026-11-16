"""
LyapInf pipeline (Algorithm 1) for systems of moderate dimension, shared by
the Couette and Nagumo experiments.

It follows `benchmark/utilities.jl`, with three changes needed once n exceeds
three. The level c* is estimated by ray sampling (Algorithm 2,
`LFI.ray_maxlevel`), exactly along each ray for polynomial dynamics, and the
covered fraction of the ball from the radius of the estimate along random
directions, since a sound estimate in nine dimensions occupies a fraction of
the ball that counting uniform samples cannot resolve. The Lyapunov function
is evaluated on batches of points through the SOS basis snapshots instead of
one point at a time. Every γ of the sweep is recorded in a table for the
paper, with its Gram matrix saved so that the level can be recomputed without
rerunning the solves, and the sweep stops once the estimates have collapsed.

Requires `LFI = LyapunovFunctionInference`, `lyapc` from MatrixEquations,
`Random` and `DelimitedFiles` to be loaded by the caller.
"""

## Sampling

"""
    uniform_sphere(n, ns; rng) → Matrix

`ns` points drawn uniformly from the unit sphere of R^n, as columns.
"""
function uniform_sphere(n, ns; rng=Random.default_rng())
    S = randn(rng, n, ns)
    return S ./ sqrt.(sum(abs2, S, dims=1))
end

"""
    sos_V(P, X) → V

Values of V = z'Pz at the columns of `X`.
"""
function sos_V(P, X)
    ν = LFI.sos_basis_order(size(X, 1), size(P, 1))
    Z = ν == 1 ? X : vcat(X, (LFI.unique_kron_snapshot_matrix(X, i) for i in 2:ν)...)
    return vec(sum(Z .* (P * Z), dims=1))
end

"""
    radial_profile(P, cstar, D; nr=400) → r

Radius of the estimate {V ≤ cstar} along each unit direction in the columns
of `D`: the first radius on a grid of `nr` points in (0, 1] at which
V ≥ cstar, or 1 if the level is not reached inside the unit ball.
"""
function radial_profile(P, cstar, D; nr=400)
    m = size(D, 2)
    rs = range(0, 1, length=nr + 1)[2:end]
    r = ones(m)
    batch = max(1, 40_000 ÷ nr)
    for j0 in 1:batch:m
        js = j0:min(j0 + batch - 1, m)
        X = reduce(hcat, (D[:, js] .* rk for rk in rs))
        Vm = reshape(sos_V(P, X), length(js), nr)
        for (jj, j) in enumerate(js)
            k = findfirst(>=(cstar), @view Vm[jj, :])
            r[j] = isnothing(k) ? 1.0 : rs[k]
        end
    end
    return r
end

## Level c*

"""
    scaled_dynamics(dynamics, R) → fR

The system ẋ = f(x) in the scaled coordinates x/R, i.e. fR(x) = f(Rx)/R. For an
`LFI.PolynomialDynamics` the homogeneous operator of degree m is multiplied by
R^(m-1), so that the result stays polynomial for the exact ray sampling; any
other callable is wrapped. Both results are callable on a state vector.
"""
function scaled_dynamics(dynamics, R)
    dynamics isa LFI.PolynomialDynamics || return x -> dynamics(R .* x) ./ R
    return LFI.PolynomialDynamics([R^(m - 1) .* op for (m, op) in enumerate(dynamics.ops)])
end

"""
    rescale_gram(P, n, R, R′) → P′

Gram matrix of the same function in the coordinates x/R′ instead of x/R:
since the basis blocks are homogeneous, z_k(x/R) = (R′/R)^k z_k(x/R′), the
block (l, k) of P is multiplied by (R′/R)^(l+k).
"""
function rescale_gram(P, n, R, R′)
    ν = LFI.sos_basis_order(n, size(P, 1))
    degrees = reduce(vcat, [fill(k, k == 1 ? n : binomial(n + k - 1, k)) for k in 1:ν])
    s = (R′ / R) .^ degrees
    return P .* (s * s')
end

"""
    estimate_cstar(P, fR, n; nu=10_000, nref=20, seed=0) → (cstar, chat, eta, xhat)

Level c* of the estimate for the scaled system ẋ = fR(x) on the unit ball by
ray sampling (Algorithm 2, `LFI.ray_maxlevel`): `nu` directions are drawn
uniformly on the unit sphere, along each ray the smallest value of V at a
point where V̇ ≥ 0 is computed exactly when `fR` is an `LFI.PolynomialDynamics`
(from a grid with bisection otherwise), and the `nref` best directions are
refined by a local search on the sphere. `chat` is that smallest value (Inf if
no sampled ray shows a failure of the decrease condition, 0 if one fails
arbitrarily close to the origin), attained at the witness `xhat`. The level
is `cstar = min(chat, cap)`, where `cap` is the minimum of V on the unit
sphere, λmin(P) for a quadratic V and the minimum over the sampled directions
otherwise (the rigorous bound λmin(P) is loose for p ≥ 2), so that Ω_c ⊂ B.
With confidence 1 - 1e-6 the decrease condition fails below `chat`, and V
drops below `cap` on the sphere, along at most a fraction `eta = ln(1e6)/nu`
of the directions.
"""
function estimate_cstar(P, fR, n; nu=10_000, nref=20, seed=0)
    res = LFI.ray_maxlevel(P, fR, n; n_directions=Int(nu), refine=nref, rng=MersenneTwister(seed))
    cap = res.p == 1 ? res.c_cap_lower : res.c_cap_sampled
    return (cstar=min(res.c_hat, cap), chat=res.c_hat, cap=cap, eta=res.eta, xhat=res.x_hat)
end

"""
    volume_fraction(P, cstar, D; nr=400) → Real

Volume of the estimate {V ≤ cstar} as a fraction of the unit ball, from its
radial profile along the uniform directions `D`: vol/vol(B) = E_d[r(d)^n].
Unlike counting uniform ball samples, this resolves estimates that occupy a
small fraction of the ball.
"""
volume_fraction(P, cstar, D; nr=400) =
    cstar > 0 ? sum(radial_profile(P, cstar, D; nr=nr) .^ size(D, 1)) / size(D, 2) : 0.0

## Algorithm 1

"""
    lyapinf(X, Xdot, order, γ, P_L; ε, W=I, relative_tolerances=true, options...) → (P, info)

LyapInf for the SOS ansatz of degree `order` with the auxiliary function
h(x) = γ x'Wx, i.e. Q = γW (W = I by default; see `auxiliary_weight`),
solved on the SPD manifold with the log-det barrier from γP_L, where P_L is
the Lyapunov matrix of `gamma_window` for the same W.

The Zubov cost scales as γ², so with `relative_tolerances` the stopping
tolerances on the Frank-Wolfe gap and on the Riemannian gradient norm (whose
affine-invariant metric makes it scale with the cost) and the barrier
schedule (defaults 1e-8, 1e-8 and 1e-2 → 1e-8) are multiplied by the cost J₀
of the initial guess, which is
γP_L in the quadratic block and the lower eigenvalue bound ε in the
higher-order block, clipped into the eigenvalue interval with a margin ε
instead of 5 % of the interval. With the absolute defaults (and the package's
default padding of the higher-order block by the midpoint of the interval)
the solver stops at once when γ ≪ 1, which happens for strongly non-normal
linearizations (‖P_L‖ ≫ 1).
"""
function lyapinf(X, Xdot, order, γ, P_L; ε, W=I, relative_tolerances=true, options...)
    n = size(X, 1)
    Q = γ * weight_matrix(W, n)
    opts = LFI.LyapInfOptions(; optimizer="manopt", manopt_method="barrier", optimize_PandQ="P",
                              polynomial_order=order, α=ε, options...)
    Pi = γ * P_L
    if relative_tolerances
        ν = order ÷ 2
        lo, hi = LFI.interval_bounds(opts, ν)
        d = LFI.sos_basis_dimension(n, ν)
        Pi = Matrix(lo * I, d, d)
        Pi[1:n, 1:n] = γ * P_L
        opts.manopt_init_margin = ε / (hi - lo)
        P0 = LFI.initial_gram(Pi, n, d, lo, hi; margin=opts.manopt_init_margin)
        J0 = LFI.zubov_cost(LFI.ZubovData(X, Xdot, Q, ν), P0)
        opts.manopt_gap_tol *= J0
        opts.manopt_grad_tol *= J0
        opts.barrier_tau0 *= J0
        opts.barrier_tau_final *= J0
    end
    P, _, info = LFI.optimize_lyapunov_manopt(X, Xdot, Q, opts; Pi=Pi)
    return P, info
end

"""
    lyapinf_direct(X, Xdot, order, γ; ε, W=I) → (P, info)

Direct solution of the LyapInf problem of degree `order` with Q = γW. The
Zubov residual is affine in P, so the cost is a convex quadratic in the
d(d+1)/2 free entries of the symmetric P, and its unconstrained minimizer is
the least-squares solution for the N × d(d+1)/2 design matrix, computed by QR
factorization. The eigenvalue constraints are imposed afterwards by clipping
the spectrum of the minimizer into [ε, (1-ε)/p]; `info.projected` tells
whether this changed P, and `info.cond` is the condition number of the design
matrix. Used for the shear flow, whose problem is so ill-conditioned that the
trust-region solver of `lyapinf` does not converge; for the quartic ansatz the
design matrix is numerically rank deficient there and the minimizer is
indefinite, so the projection is essential.
"""
function lyapinf_direct(X, Xdot, order, γ; ε, W=I)
    ν = order ÷ 2
    Z, Zdot = LFI.sos_basis_snapshots(X, Xdot, ν)
    h = γ .* vec(sum(X .* (weight_matrix(W, size(X, 1)) * X), dims=1))
    d, N = size(Z)
    pairs = [(i, j) for j in 1:d for i in 1:j]
    M = Matrix{Float64}(undef, N, length(pairs))
    for (c, (i, j)) in enumerate(pairs)
        zi, zj, żi, żj = Z[i, :], Z[j, :], Zdot[i, :], Zdot[j, :]
        M[:, c] = i == j ? 2 .* żi .* zi .- h .* zi .* zi : 2 .* (żi .* zj .+ zi .* żj) .- 2 .* h .* zi .* zj
    end
    p = -(M \ h)
    P = zeros(d, d)
    for (c, (i, j)) in enumerate(pairs)
        P[i, j] = P[j, i] = p[c]
    end
    lo, hi = ε, (1 - ε) / ν
    λ, U = eigen(Symmetric(P))
    projected = any(λ .< lo) || any(λ .> hi)
    projected && (P = U * Diagonal(clamp.(λ, lo, hi)) * U')
    return Matrix(Symmetric(P)), (gap=NaN, eigenvalues=clamp.(λ, lo, hi), cond=cond(M), projected=projected)
end

"Dense n × n matrix of the weight `W` (a matrix, or the identity `I`)."
weight_matrix(W, n) = W isa UniformScaling ? Matrix{Float64}(W, n, n) : Matrix{Float64}(W)

"""
    auxiliary_weight(X, Xdot, weight) → W

Weight W of the auxiliary function h(x) = γ x'Wx. `weight = :identity` gives
W = I, the choice of the paper's benchmarks. `weight = :symmetric` gives the
negative symmetric part of the least-squares linear model ẋ ≈ Âx,
W = -(Â + Â')/λmax(Â + Â'), normalized so that W ⪰ I; it requires the
symmetric part of Â to be negative definite. With this W the Lyapunov
equation Â'P + PÂ = -W, which fixes the quadratic part of the Zubov solution
for small γ, has the solution P = I/|λmax(Â + Â')| when Â is symmetric, so the
quadratic part of the inferred function starts from the energy instead of
from the solution for W = I, whose sublevel sets are thin along the slowest
mode of a stiff linearization. Only the data enter W.
"""
function auxiliary_weight(X, Xdot, weight)
    n = size(X, 1)
    weight == :identity && return Matrix(1.0I, n, n)
    @assert weight == :symmetric "Unknown weight $(weight)"
    Â = Xdot / X
    S = Symmetric(Â + Â')
    @assert eigmax(S) < 0 "The symmetric part of the least-squares linear model is not negative definite."
    return Matrix(-S ./ abs(eigmax(S)))
end

"""
    gamma_window(X, Xdot; ε, W=I) → (P_L, γlo, γhi)

Least-squares linear model ẋ ≈ Âx, its Lyapunov matrix Â'P_L + P_L Â = -W,
and the window ε/λmin(P_L) ≤ γ ≤ (1-ε)/λmax(P_L) of the auxiliary scaling.
"""
function gamma_window(X, Xdot; ε, W=I)
    Â = Xdot / X
    @assert all(real.(eigvals(Â)) .< 0) "The least-squares linear model is not Hurwitz."
    P_L = lyapc(Matrix(Â'), weight_matrix(W, size(X, 1)))
    λ = eigvals(Symmetric(P_L))
    κ = maximum(λ) / minimum(λ)
    @assert κ < (1 - ε) / ε "Empty γ window: cond(P_L) = $(κ) exceeds (1-ε)/ε."
    return P_L, ε / minimum(λ), (1 - ε) / maximum(λ)
end

"""
    lyapinf_sweep(X, Xdot, dynamics, order; R, ε, nγ, nu=10_000, nref=20, ndir=2000, seed=0,
                  solver=:barrier, weight=:identity, collapse_ratio=1e-3, collapse_runs=2, diagnostic=nothing,
                  savedir=nothing, tag="", options...) → NamedTuple

Algorithm 1 for one degree: scale the data by `R`, sweep `nγ` values of γ
across the window, infer P for each with the barrier solver `lyapinf`
(`solver=:barrier`) or the direct solution `lyapinf_direct` (`:direct`),
estimate c* by ray sampling with `nu` directions and `nref` refined
directions (`estimate_cstar`), and keep the γ whose estimate has the largest
volume (`volume_fraction` on `ndir` directions). The auxiliary function is
h(x) = γ x'Wx with W from `auxiliary_weight(X, Xdot, weight)`, computed once
from the scaled data, and the γ window is the one for that W. `dynamics` is the system in
the original coordinates, an `LFI.PolynomialDynamics` (exact ray sampling) or
a callable f(x). Returns the selected `γ`, `P` (scaled coordinates), `cstar`,
`chat` and `eta` of the ray sampling estimate, `fraction`, the Frank-Wolfe
`gap` (barrier) or the condition number `cond` of the design matrix and the
`projected` flag (direct), the wall-clock `time` of the selected solve,
closures `V` and `Vdot` in the original coordinates, `Vs` in the scaled
coordinates, and the `sweep` table of all γ.

The sweep stops early once the volume fraction has stayed below
`collapse_ratio` times the best value, or at zero, for `collapse_runs`
consecutive γ: in these experiments the estimates shrink by orders of
magnitude towards the upper end of the window while the solves there take
the longest, as P is pushed against the upper eigenvalue bound, and a
function whose decrease condition fails at the origin (c* = 0) for
consecutive γ does not recover further up the window. A function `diagnostic(P, γ)` is
evaluated for every γ and recorded in the table (NaN if `nothing`); it is not
used by the method. With `savedir`, the Gram matrix of every γ is saved as
`gram_<tag>degree<order>_gamma<k>.csv`. Remaining `options` go to `lyapinf`.
"""
function lyapinf_sweep(X, Xdot, dynamics, order; R, ε, nγ, nu=10_000, nref=20, ndir=2000, seed=0, solver=:barrier, weight=:identity,
                       collapse_ratio=1e-3, collapse_runs=2, diagnostic=nothing, savedir=nothing, tag="", options...)
    n = size(X, 1)
    Xs, Xdots = X ./ R, Xdot ./ R
    fR = scaled_dynamics(dynamics, R)
    directions = uniform_sphere(n, ndir; rng=MersenneTwister(seed))

    W = auxiliary_weight(Xs, Xdots, weight)
    P_L, γlo, γhi = gamma_window(Xs, Xdots; ε=ε, W=W)
    println("Degree $(order): d = $(LFI.sos_basis_dimension(n, order ÷ 2)), N = $(size(X, 2)), ",
            "γ window [$(round(γlo, sigdigits=3)), $(round(γhi, sigdigits=3))]")
    flush(stdout)

    best = nothing
    sweep = NamedTuple[]
    collapsed = 0
    for (k, γ) in enumerate(exp10.(range(log10(γlo), log10(γhi), length=nγ)))
        t0 = time()
        P, info = solver == :direct ? lyapinf_direct(Xs, Xdots, order, γ; ε=ε, W=W) :
                  lyapinf(Xs, Xdots, order, γ, P_L; ε=ε, W=W, options...)
        elapsed = time() - t0
        isnothing(savedir) || writedlm(joinpath(savedir, "gram_$(tag)degree$(order)_gamma$(k).csv"), P, ',')
        level = estimate_cstar(P, fR, n; nu, nref, seed)
        fraction = volume_fraction(P, level.cstar, directions)
        diag = isnothing(diagnostic) ? NaN : diagnostic(P, γ)
        λ = extrema(info.eigenvalues)
        κ, projected = solver == :direct ? (info.cond, info.projected) : (NaN, false)
        note = solver == :direct ? "cond = $(round(κ, sigdigits=2))$(projected ? " (projected)" : "")" :
               "FW gap = $(round(info.gap, sigdigits=2))"
        println("  γ = $(round(γ, sigdigits=3))  c* = $(round(level.cstar, sigdigits=4)) (ĉ = $(round(level.chat, sigdigits=4)))  ",
                "|Ω|/|B_R| = $(round(fraction, sigdigits=3))  $(note)  ",
                "λ(P) ∈ [$(round(λ[1], sigdigits=3)), $(round(λ[2], sigdigits=3))]  ($(round(elapsed, digits=1)) s)",
                isnan(diag) ? "" : "  diagnostic = $(round(diag, sigdigits=3))")
        flush(stdout)
        push!(sweep, (γ=γ, cstar=level.cstar, chat=level.chat, fraction=fraction, gap=info.gap, cond=κ, projected=projected,
                      time=elapsed, diagnostic=diag))
        if isnothing(best) || fraction > best.fraction
            V, Vdot = LFI.sos_lyapunov_functions(P, n; f=x -> fR(x))
            best = (order=order, γ=γ, P=P, cstar=level.cstar, chat=level.chat, eta=level.eta, fraction=fraction,
                    gap=info.gap, cond=κ, projected=projected, time=elapsed,
                    V=x -> V(x ./ R), Vdot=x -> Vdot(x ./ R), Vs=V, R=R)
        end
        collapsed = (fraction < collapse_ratio * best.fraction || fraction == 0) ? collapsed + 1 : 0
        if collapsed >= collapse_runs
            println("  sweep stopped: |Ω|/|B_R| ", best.fraction == 0 ? "zero" : "below $(collapse_ratio) of the best value",
                    " for $(collapse_runs) consecutive γ")
            break
        end
    end
    println("Degree $(order): selected γ = $(round(best.γ, sigdigits=3)), c* = $(round(best.cstar, sigdigits=4)), ",
            "|Ω|/|B_R| = $(round(best.fraction, sigdigits=3))")
    return merge(best, (sweep=sweep,))
end

## Reference stability regions

"""
    plane_embedding((i, j), n) → (a, b) -> x

Map of a point of the coordinate plane `(i, j)` to the state of R^n.
"""
plane_embedding((i, j), n) = (a, b) -> (x = zeros(n); x[i] = a; x[j] = b; x)

"""
    plane_truth(test, (i, j), n, lims; width) → (xs, ys, mask)

Reference stability region on the coordinate plane `(i, j)`: `mask[k, l]` is
true when `test` passes at the grid node `(xs[k], ys[l])` of spacing `width`.
"""
function plane_truth(test, (i, j), n, lims; width)
    embed = plane_embedding((i, j), n)
    xs = range(lims..., step=width)
    return xs, xs, [test(embed(a, b)) for a in xs, b in xs]
end

## Geometry of the estimate

"""
    boundary_radius(V, cstar, d; rmax, nmarch=400) → r

Distance from the origin to the boundary of the estimate {V ≤ cstar} along
the unit direction `d`: the first r ∈ (0, rmax] with V(r d) ≥ cstar, found by
marching and bisection, or `rmax` if the level is not reached.
"""
function boundary_radius(V, cstar, d; rmax, nmarch=400)
    rs = range(0, rmax, length=nmarch + 1)
    k = findfirst(r -> V(r .* d) >= cstar, rs[2:end])
    isnothing(k) && return rmax
    lo, hi = rs[k], rs[k+1]
    for _ in 1:40
        mid = (lo + hi) / 2
        V(mid .* d) >= cstar ? (hi = mid) : (lo = mid)
    end
    return (lo + hi) / 2
end

"""
    inscribed_radius(est, n; ndir=2000, seed=0) → r

Radius of the largest ball centered at the origin inside the estimate: for a
quadratic V it is R √(c*/λmax(P)); otherwise the minimum of `boundary_radius`
over `ndir` random directions.
"""
function inscribed_radius(est, n; ndir=2000, seed=0)
    size(est.P, 1) == n && return est.R * sqrt(est.cstar / eigmax(Symmetric(est.P)))
    D = uniform_sphere(n, ndir; rng=MersenneTwister(seed))
    return est.R * minimum(boundary_radius(est.Vs, est.cstar, d; rmax=1.0) for d in eachcol(D))
end

"""
    skp_level(P, op, R) → (P=Pq, cstar, radius)

Norm-bound level of Sawant, Kramer and Peherstorfer (SKP, `LFI.skp_levelsurface`
with `published=false`, the certified bound) for the quadratic SOS Lyapunov
function with Gram matrix `P` in the coordinates x = q/R (the bound is derived
for quadratic functions only): the leading n × n block P₁₁ of `P` (all of it
for a quadratic function) defines
V₂(q) = (q/R)' P₁₁ (q/R), and the bound gives the sublevel set
{q : q' Pq q < cstar}, Pq = P₁₁/R², on which V̇₂ < 0 for the quadratic-cubic
ROM `op` with non-redundant operators `A2u`, `A3u`, and the radius of the
largest ball inside it. The non-redundant operators are expanded to their
symmetric redundant forms, whose spectral norms give the tightest bound of
this kind.
"""
function skp_level(P, op, R)
    n = size(op.A, 1)
    Pq = Matrix(P[1:n, 1:n]) ./ R^2
    redundant(Au, p) = Matrix(Au * LFI.elimat(n, p) * LFI.symmtzrmat(n, p))
    ρ, c = LFI.skp_levelsurface(Pq, Matrix(op.A); A2=redundant(op.A2u, 2), A3=redundant(op.A3u, 3), dims=(1, 2, 3))
    return (P=Pq, cstar=c, radius=ρ)
end

"""
    write_sweep(path, estimates)

Save the γ sweeps of several estimates (one per degree) to a CSV file.
"""
function write_sweep(path, estimates)
    open(path, "w") do io
        println(io, "degree,gamma,cstar,c_hat,fraction,gap,cond,projected,time,diagnostic,selected")
        for est in estimates, row in est.sweep
            println(io, join([est.order, row.γ, row.cstar, row.chat, row.fraction, row.gap, row.cond, row.projected ? 1 : 0,
                              row.time, row.diagnostic, row.γ == est.γ ? 1 : 0], ","))
        end
    end
end
