"""
Probabilistic lower-bound certificate of the level c_F by relaxed ray sampling
(paper draft, Section "Probabilistic certification of the stability region",
Theorem "High-probability stability-region certificate" with k = 1).

EXPERIMENTAL: this file is self-contained and nothing else depends on it. It
only reads Gram matrices and operators; removing it (and the two drivers that
include it) restores the repository to its previous state.

Setting (scaled coordinates, unit ball): V(x) = z(x)'Pz(x), polynomial
dynamics f = Σ_m F_m x^{⊗m}. With directional Lipschitz bounds

    |V(ρu) - V(ρv)|       ≤ L_V(ρ) ‖u - v‖,
    |Vdot(ρu) - Vdot(ρv)| ≤ L_W(ρ) ‖u - v‖,

the relaxed ray value for a tolerance h is

    ℓ_h(u) = inf { V(ρu) - h L_V(ρ) : ρ ∈ (0,1],  Vdot(ρu) ≥ -h L_W(ρ) },

and with n_u independent uniform directions,

    Pr[ max(0, min_i ℓ_h(u_i)) ≤ c_F ] ≥ 1 - (1 - a_n(h))^{n_u},

a_n(h) the measure of the spherical cap of chordal radius h.

Two adaptations to the implementation, which uses the unique (non-redundant)
monomials in z instead of the full Kronecker powers of the draft:
  * the Lipschitz constants keep the form of the draft's lemma with the blocks
    P_lk of the unique-monomial Gram matrix, because each block z_k is a
    selection of entries of u^{⊗k} (so ‖z_k(u)‖ ≤ 1 and z_k is k-Lipschitz on
    the sphere); `lipschitz_check` tests this numerically;
  * ‖z(u)‖² = p does not hold on the sphere, only ‖z(u)‖² ≥ 1, so the rigorous
    boundary bound is c_∂ ≥ λmin(P), not p λmin(P).

Not in the draft: λmin(P) is loose for p ≥ 2, so a second boundary bound is
reported next to it, min_i V(u_i) - h L_V(1). It is valid with the same
probability and without a union bound if the two terms of c* are merged into
one infimum over directions, c* = inf_u min(ψ(u), V(u)), whose relaxed value
is min(ℓ_h(u), V(u) - h L_V(1)): the cap around a minimizing direction of the
merged function then serves both terms.

Also not in the draft: the variant `exact_quadratic=true`. The proof of the
theorem only needs, for every v within h of the sampled direction u, an upper
bound on Vdot(ρv) and a lower bound on V(ρv); the Lipschitz bounds are one
choice. The quadratic terms are sign definite, so they can be bounded without
any relaxation: with S = sym(P₁₁F₁) and μ = λmin(-S),

    2 v'Sv ρ²   ≤ min(-2μ, 2 u'Su + 4h‖S‖) ρ²,
    v'P₁₁v ρ²   ≥ max(λmin(P₁₁), u'P₁₁u - 2h‖P₁₁‖) ρ²,

and the Lipschitz relaxation is applied to the terms of degree ≥ 3 only. The
relaxed constraint is then infeasible near the origin for every h (when
μ > 0), which removes the origin threshold h₀ of the draft's relaxation.

Requires `LFI = LyapunovFunctionInference`, `LinearAlgebra`, `Random` and
`DelimitedFiles` to be loaded by the caller.
"""

## Spherical caps

"Composite Simpson rule with `nq` (odd) nodes."
function simpson(g, a, b, nq=20_001)
    x = range(a, b, length=nq)
    w = [i == 1 || i == nq ? 1.0 : (iseven(i) ? 4.0 : 2.0) for i in 1:nq]
    return step(x) / 3 * sum(w .* g.(x))
end

"""
    cap_probability(n, h) → a_n(h)

Probability that a uniform direction on the unit sphere of R^n lies within
Euclidean distance `h` of a fixed direction (angle 2 asin(h/2)).
"""
function cap_probability(n, h)
    h >= 2 && return 1.0
    h <= 0 && return 0.0
    θ = 2asin(h / 2)
    n == 2 && return θ / π
    n == 3 && return h^2 / 4
    return simpson(t -> sin(t)^(n - 2), 0.0, θ) / simpson(t -> sin(t)^(n - 2), 0.0, π)
end

"""
    cap_radius(n, a) → h

Smallest h ∈ (0, 2] with a_n(h) ≥ a, by bisection in log h.
"""
function cap_radius(n, a)
    lo, hi = 1e-12, 2.0
    for _ in 1:200
        mid = sqrt(lo * hi)
        cap_probability(n, mid) >= a ? (hi = mid) : (lo = mid)
    end
    return hi
end

"Tolerance h for which n_u directions give the confidence 1 - β: a_n(h) = 1 - β^(1/n_u)."
calibrated_tolerance(n, n_u, β) = cap_radius(n, -expm1(log(β) / n_u))

"Number of directions needed for the confidence 1 - β at the tolerance h."
required_directions(n, h, β) = log(β) / log1p(-cap_probability(n, h))

## Directional Lipschitz bounds (draft lemma "Directional Lipschitz bounds for polynomial systems")

"""
    lipschitz_polynomials(P, p, D) → (LV, LW)

Coefficients (entry q+1 ↔ ρ^q) of
L_V(ρ) = Σ_{l,k} (l+k) ‖P_lk‖ ρ^{l+k} and
L_W(ρ) = 2 Σ_{l,k,m} k (l+k+m-1) ‖P_lk‖ ‖F_m‖ ρ^{l+k+m-1},
with the lengths of the coefficient vectors of V(ρu) and Vdot(ρu) returned by
`LFI._ray_polynomials`.
"""
function lipschitz_polynomials(P, p, D)
    n, M = D.n, length(D)
    ranges = LFI._basis_block_ranges(n, p)
    normP = [opnorm(P[ranges[l], ranges[k]]) for l in 1:p, k in 1:p]
    normF = [isempty(op) ? 0.0 : opnorm(op) for op in D.ops]
    LV, LW = zeros(2p + 1), zeros(2p + M)
    for l in 1:p, k in 1:p
        LV[l+k+1] += (l + k) * normP[l, k]
        for m in 1:M
            LW[l+k+m] += 2k * (l + k + m - 1) * normP[l, k] * normF[m]
        end
    end
    return LV, LW
end

"""
    origin_threshold(P, D) → h₀

Tolerance above which the certificate is zero whatever the samples: near the
origin Vdot(ρu) ≈ 2 w₂(u) ρ², w₂(u) = u'P₁₁F₁u, and L_W(ρ) ≈ 4‖P₁₁‖‖F₁‖ρ², so
the relaxed constraint holds for arbitrarily small ρ along some direction
unless h < h₀ = min_u(-w₂(u)) / (2‖P₁₁‖‖F₁‖).
"""
function origin_threshold(P, D)
    n = D.n
    P11, A = P[1:n, 1:n], D.ops[1]
    μ = eigmin(Symmetric(-(P11 * A + A' * P11) / 2))
    return μ / (2 * opnorm(P11) * opnorm(A))
end

"""
    lipschitz_check(P, p, D; npairs=20_000, δ=1e-3, seed=0) → (ratioV, ratioW)

Largest observed |ΔV| / (L_V(ρ)‖u-v‖) and |ΔVdot| / (L_W(ρ)‖u-v‖) over pairs of
directions at distance ≈ δ and uniform radii; both must be at most one, and
their size shows how loose the bounds are.
"""
function lipschitz_check(P, p, D; npairs=20_000, δ=1e-3, seed=0)
    rng = MersenneTwister(seed)
    n = D.n
    LV, LW = lipschitz_polynomials(P, p, D)
    U = LFI._uniform_directions(n, npairs, rng)
    Vp = U .+ δ .* randn(rng, n, npairs)
    Vp ./= sqrt.(sum(abs2, Vp, dims=1))
    Vu, Wu = LFI._ray_polynomials(P, p, D, U)
    Vv, Wv = LFI._ray_polynomials(P, p, D, Vp)
    ratioV = ratioW = 0.0
    for b in 1:npairs
        ρ, dist = rand(rng), norm(U[:, b] - Vp[:, b])
        ratioV = max(ratioV, abs(evalpoly(ρ, Vu[:, b]) - evalpoly(ρ, Vv[:, b])) / (evalpoly(ρ, LV) * dist))
        ratioW = max(ratioW, abs(evalpoly(ρ, Wu[:, b]) - evalpoly(ρ, Wv[:, b])) / (evalpoly(ρ, LW) * dist))
    end
    return ratioV, ratioW
end

## Relaxed ray problem

"""
    relaxed_ray_value(Qc, Rc) → ℓ

inf { Q(ρ) : ρ ∈ (0, 1], R(ρ) ≥ 0 } for the polynomials with coefficients `Qc`,
`Rc` (entry q+1 ↔ ρ^q), R(ρ) = ρ² r̂(ρ); Inf if the constraint never holds.
The roots of r̂ split (0, 1) into intervals of constant sign; on a feasible
interval Q is minimized at an endpoint or a critical point. Every root of r̂
is feasible (R = 0), which covers isolated feasible points, and a feasible
interval starting at 0 contributes the limit Q(0⁺) = 0.
"""
function relaxed_ray_value(Qc, Rc)
    r̂ = Rc[3:end]
    roots = LFI._real_roots_in(r̂, 0.0, 1.0)
    dQ = [k * Qc[k+1] for k in 1:length(Qc)-1]
    best = Inf
    for ρ in roots
        best = min(best, evalpoly(ρ, Qc))
    end
    bps = vcat(0.0, roots, 1.0)
    for i in 1:length(bps)-1
        α, β = bps[i], bps[i+1]
        β > α || continue
        evalpoly((α + β) / 2, r̂) >= 0 || continue
        α == 0 && (best = min(best, 0.0))
        best = min(best, evalpoly(β, Qc))
        for ρ in LFI._real_roots_in(dQ, α, β)
            best = min(best, evalpoly(ρ, Qc))
        end
    end
    return best
end

## Certificate

"""
    ray_certificate(P, D, n; hs, n_directions, β=1e-6, batch=10_000, seed=0) → NamedTuple

Relaxed ray sampling for the Gram matrix `P` and the scaled polynomial
dynamics `D` on the unit ball of R^n, for every tolerance in `hs`, on the same
`n_directions` uniform directions. `h = 0` gives the plain ray value ψ, so its
minimum is the unrefined estimate ĉ of Algorithm 2.

Returns `p`, `λmin` (rigorous boundary bound, see the header), the origin
threshold `h0`, the calibrated tolerance `hcal` for (n_directions, β), and
`rows`, one per h, with
- `a`: cap probability, `beta`: failure probability (1-a)^{n_directions} of
  the certificate at this h with the directions used, `n_required`: number of
  directions needed for the confidence 1 - β;
- `ell`: min_i ℓ_h(u_i), `c_lower = max(0, ell)`, `c_cert = min(c_lower, λmin)`
  (the draft's level, with λmin(P) for p λmin(P));
- `cap_relaxed = min_i V(u_i) - h L_V(1)` and `c_cert_cap = max(0, min(c_lower,
  cap_relaxed))`, the level with the sampled boundary bound of the header.

A row with `beta` > β is not a certificate at the confidence 1 - β: its
`c_cert` only shows what the level could be, at best, with `n_required`
directions (more directions can only lower the minimum).

Once the minimum for some h is ≤ 0 the level is zero and that h is skipped
for the remaining directions.
"""
function ray_certificate(P, D, n; hs, n_directions, β=1e-6, batch=10_000, seed=0, exact_quadratic=false)
    Pm = Matrix{Float64}(Symmetric(Matrix{Float64}(P)))
    p = LFI.sos_basis_order(n, size(Pm, 1))
    LV, LW = lipschitz_polynomials(Pm, p, D)
    rng = MersenneTwister(seed)
    ell = fill(Inf, length(hs))
    capmin = Inf                                  # min_i V(u_i) on the unit sphere
    P11, A = Pm[1:n, 1:n], D.ops[1]
    S = Symmetric((P11 * A + A' * P11) / 2)         # Vdot(ρu) = 2 u'Su ρ² + O(ρ³)
    μ, L2, v2floor = eigmin(-S), 4 * opnorm(S), eigmin(Symmetric(P11))
    done = 0
    while done < n_directions
        B = min(batch, n_directions - done)
        U = LFI._uniform_directions(n, B, rng)
        Vc, Wc = LFI._ray_polynomials(Pm, p, D, U)
        capmin = min(capmin, minimum(sum(Vc, dims=1)))
        for (j, h) in enumerate(hs)
            ell[j] <= 0 && continue
            vals = Vector{Float64}(undef, B)
            Threads.@threads for b in 1:B
                Qc, Rc = Vc[:, b] .- h .* LV, Wc[:, b] .+ h .* LW
                if exact_quadratic               # sign-definite quadratic terms bounded exactly (see the header)
                    Qc[3] = max(v2floor, Qc[3])
                    Rc[3] = min(-2μ, Wc[3, b] + h * L2)
                end
                vals[b] = relaxed_ray_value(Qc, Rc)
            end
            ell[j] = min(ell[j], minimum(vals))
        end
        done += B
    end
    λmin = eigmin(Symmetric(Pm))
    rows = map(enumerate(hs)) do (j, h)
        a = cap_probability(n, h)
        c_lower = max(0.0, ell[j])
        cap_relaxed = capmin - h * sum(LV)
        (h=h, a=a, beta=h == 0 ? 1.0 : exp(n_directions * log1p(-a)), n_required=h == 0 ? Inf : required_directions(n, h, β),
         ell=ell[j], c_lower=c_lower, c_cert=min(c_lower, λmin), cap_relaxed=cap_relaxed, c_cert_cap=max(0.0, min(c_lower, cap_relaxed)))
    end
    return (p=p, λmin=λmin, capmin=capmin, h0=exact_quadratic ? Inf : origin_threshold(Pm, D), hcal=calibrated_tolerance(n, n_directions, β), rows=rows,
            n_directions=n_directions, β=β)
end

"""
    run_certificates(cases, outdir; n_directions, β=1e-6, sweep=10.0 .^ (-4:0.5:-1), seed=0)

Certificate for every case `(label, n, degree, P, D, level)` (`level` the saved
level c* of Algorithm 2, with refinement and the sampled boundary value). The tolerances are 0, the
calibrated one, and `sweep`. Writes `certificate_summary.csv` (one row per
case, at the calibrated tolerance), `certificate_sweep.csv` (one row per case
and h) and `settings.csv` to `outdir`, and prints both tables.
"""
function run_certificates(cases, outdir; n_directions, β=1e-6, sweep=10.0 .^ (-4:0.5:-1), seed=0, exact_quadratic=false)
    mkpath(outdir)
    summary = ["label" "n" "degree" "n_directions" "beta" "level_saved" "chat_sampled" "cap_sampled" "lambda_min" "h_origin" "h_calibrated" "ell" "c_lower" "c_cert" "cap_relaxed" "c_cert_cap" "lipschitz_ratio_V" "lipschitz_ratio_Vdot" "time_s"]
    table = ["label" "n" "degree" "h" "cap_probability" "beta_at_n_directions" "n_required" "ell" "c_lower" "c_cert" "cap_relaxed" "c_cert_cap"]
    for case in cases
        hcal = calibrated_tolerance(case.n, n_directions, β)
        hs = sort(unique(vcat(0.0, hcal, collect(sweep))))
        t = @elapsed res = ray_certificate(case.P, case.D, case.n; hs, n_directions, β, seed, exact_quadratic)
        ratioV, ratioW = lipschitz_check(Matrix{Float64}(Symmetric(Matrix{Float64}(case.P))), res.p, case.D; seed)
        chat0 = res.rows[findfirst(r -> r.h == 0, res.rows)].ell
        cal = res.rows[findfirst(r -> r.h == hcal, res.rows)]
        summary = [summary; [case.label case.n case.degree n_directions β case.level chat0 res.capmin res.λmin res.h0 hcal cal.ell cal.c_lower cal.c_cert cal.cap_relaxed cal.c_cert_cap ratioV ratioW t]]
        println("\n$(case.label), degree $(case.degree) (n = $(case.n), p = $(res.p)):  saved level c* = $(round(case.level, sigdigits=4));  ",
                "on these directions ĉ = $(round(chat0, sigdigits=4)), min V on the sphere = $(round(res.capmin, sigdigits=4));  λmin(P) = $(round(res.λmin, sigdigits=4));\n    ",
                "origin threshold h₀ = $(round(res.h0, sigdigits=3));  Lipschitz check $(round(ratioV, sigdigits=2)) (V), ",
                "$(round(ratioW, sigdigits=2)) (V̇);  $(round(t, digits=1)) s")
        for r in res.rows
            r.h == 0 && continue
            table = [table; [case.label case.n case.degree r.h r.a r.beta r.n_required r.ell r.c_lower r.c_cert r.cap_relaxed r.c_cert_cap]]
            println("    h = $(rpad(round(r.h, sigdigits=3), 9))", r.h == hcal ? "*" : " ",
                    "  c_cert = $(rpad(round(r.c_cert, sigdigits=4), 10))  with sampled cap: $(rpad(round(r.c_cert_cap, sigdigits=4), 10))  (min ℓ = $(rpad(round(r.ell, sigdigits=4), 10)))",
                    "  failure prob. = $(rpad(round(r.beta, sigdigits=2), 8))  directions for 1-β: $(round(r.n_required, sigdigits=2))")
        end
        flush(stdout)
    end
    println("\n(* calibrated tolerance: confidence 1 - $(β) with $(n_directions) directions)")
    writedlm(joinpath(outdir, "certificate_summary.csv"), summary, ',')
    writedlm(joinpath(outdir, "certificate_sweep.csv"), table, ',')
    writedlm(joinpath(outdir, "settings.csv"), ["n_directions" n_directions; "beta" β; "seed" seed; "k" 1; "boundary_bound" "lambda_min(P)"; "exact_quadratic" exact_quadratic], ',')
    @info "Saved the certificates to $(outdir)"
end
