"""
Training data, the LyapInf pipeline of Algorithm 1, and the reference
stability regions shared by the benchmark examples.

Algorithm 1: discard trajectories that do not converge and pairs outside the
domain of interest B_R, scale the data into the unit ball, sweep the auxiliary
scaling γ (Q = γI) over the window given by the linear model, solve LyapInf on
the SPD manifold with a log-det barrier for each γ, estimate the level c* by
ray sampling (Algorithm 2), and keep the γ whose estimate covers the largest
fraction of the ball.
"""

"""
    generate_data(f, ICs; tf, dt, R, τconv) → X, Xdot

Simulate from each initial condition, keep the trajectories with
`‖x(tf)‖ ≤ τconv`, keep their states inside `‖x‖ ≤ R`, and evaluate `ẋ = f(x)`
at the kept states.
"""
function generate_data(f, ICs; tf, dt, R, τconv)
    trajectories = [rk4(f, x0; tf=tf, dt=dt) for x0 in ICs]
    kept = filter(X -> norm(X[:, end]) <= τconv, trajectories)
    @info "Kept $(length(kept)) of $(length(ICs)) trajectories (‖x(tf)‖ ≤ $(τconv))."
    X = reduce(hcat, [X[:, vec(sum(abs2, X, dims=1)) .<= R^2] for X in kept])
    @info "Total number of data points: $(size(X, 2))"
    return X, reduce(hcat, f.(eachcol(X)))
end

"""
    gamma_window(X, Xdot; ε) → (P_L, γlo, γhi)

Fit `ẋ ≈ Âx` by least squares, solve `Â'P_L + P_L Â = -I`, and return the
window `ε/λmin(P_L) ≤ γ ≤ (1-ε)/λmax(P_L)` of the auxiliary scaling.
"""
function gamma_window(X, Xdot; ε)
    Â = Xdot / X
    @assert all(real.(eigvals(Â)) .< 0) "The least-squares linear model is not Hurwitz."
    P_L = lyapc(Matrix(Â'), Matrix(1.0I, size(X, 1), size(X, 1)))
    λ = eigvals(Symmetric(P_L))
    return P_L, ε / minimum(λ), (1 - ε) / maximum(λ)
end

"""
    lyapinf(X, Xdot, order, γ, P_L; ε) → (P, info)

LyapInf for the SOS ansatz of degree `order` with `Q = γI`, solved on the SPD
manifold with the log-det barrier, starting from `γP_L`.
"""
function lyapinf(X, Xdot, order, γ, P_L; ε)
    n = size(X, 1)
    options = LFI.LyapInfOptions(
        optimizer="manopt", manopt_method="barrier", optimize_PandQ="P",
        polynomial_order=order, α=ε,
    )
    P, _, info = LFI.optimize_lyapunov_manopt(X, Xdot, γ * Matrix(1.0I, n, n), options; Pi=γ * P_L)
    return P, info
end

"""
    scaled_dynamics(f, R; ops=nothing) → fR

The system in the scaled coordinates x/R, fR(x) = f(Rx)/R. With the
homogeneous operators `ops = [A, F, E, …]` of a polynomial f, the result is a
`PolynomialDynamics` whose degree-m operator is multiplied by R^(m-1), so that
the ray sampling solves each ray exactly; otherwise f is wrapped as a black box.
"""
function scaled_dynamics(f, R; ops=nothing)
    isnothing(ops) && return x -> f(R .* x) ./ R
    return LFI.PolynomialDynamics([R^(m - 1) .* op for (m, op) in enumerate(ops)])
end

"""
    estimate_cstar(P, fR, n; nu, nref, K, seed) → NamedTuple

Level c* by ray sampling (Algorithm 2) with `nu` uniform directions and the
`nref` best refined. Along each ray the smallest V at a point with V̇ ≥ 0 is
exact for a `PolynomialDynamics`, and found on a grid of `K` radii with
bisection for a black-box f. Returns `chat` (∞ if no sampled ray shows a
failure of the decrease condition), the cap `cap` on the unit sphere (λmin(P)
for a quadratic V, the sampled minimum otherwise), `cstar = min(chat, cap)`,
the resolution `eta = ln(1e6)/nu`, and the witness `xhat`.
"""
function estimate_cstar(P, fR, n; nu, nref=20, K=256, seed=0)
    res = LFI.ray_maxlevel(P, fR, n; n_directions=Int(nu), refine=nref, K=K, rng=MersenneTwister(seed))
    cap = res.p == 1 ? res.c_cap_lower : res.c_cap_sampled
    return (cstar=min(res.c_hat, cap), chat=res.c_hat, cap=cap, eta=res.eta, xhat=res.x_hat)
end

"""
    ball_fraction(V, c, samples) → Real

Fraction of the unit ball covered by `{V ≤ c}`, estimated on uniform samples.
"""
ball_fraction(V, c, samples) = count(x -> V(x) <= c, eachcol(samples)) / size(samples, 2)

const SWEEP_HEADER = ["degree" "gamma" "cstar" "chat" "cap" "fraction" "gap" "lambda_min" "lambda_max" "time_s"]

"""
    lyapinf_sweep(X, Xdot, f, order; R, ε, nγ, nu, ops=nothing) → (best, sweep)

Algorithm 1 for one degree. `best` holds the selected `γ`, the Gram matrix `P`
(scaled coordinates), the level `cstar` with `chat` and `cap`, the covered
fraction of B_R, and `V`, `Vdot` in original coordinates. `sweep` has one row
per γ with the columns of `SWEEP_HEADER`. `ops` are the homogeneous operators
of a polynomial f, used for the exact ray sampling.
"""
function lyapinf_sweep(X, Xdot, f, order; R, ε, nγ, nu, ops=nothing)
    n = size(X, 1)
    Xs, Xdots = X ./ R, Xdot ./ R
    fR = x -> f(R .* x) ./ R
    dynamics = scaled_dynamics(f, R; ops=ops)
    samples = reduce(hcat, ball_ic(1.0, 50_000, n; rng=MersenneTwister(0)))

    P_L, γlo, γhi = gamma_window(Xs, Xdots; ε=ε)
    println("Degree $(order): γ window [$(round(γlo, sigdigits=3)), $(round(γhi, sigdigits=3))]")

    best = nothing
    sweep = zeros(0, length(SWEEP_HEADER))
    for γ in exp10.(range(log10(γlo), log10(γhi), length=nγ))
        t = @elapsed begin
            P, info = lyapinf(Xs, Xdots, order, γ, P_L; ε=ε)
            V, Vdot = LFI.sos_lyapunov_functions(P, n; f=fR)
            level = estimate_cstar(P, dynamics, n; nu=nu)
        end
        fraction = ball_fraction(V, level.cstar, samples)
        λ = extrema(info.eigenvalues)
        sweep = [sweep; [order γ level.cstar level.chat level.cap fraction info.gap λ[1] λ[2] t]]
        println("  γ = $(round(γ, sigdigits=3))  c* = $(round(level.cstar, sigdigits=4))  ",
                "(ĉ = $(round(level.chat, sigdigits=4)), cap $(round(level.cap, sigdigits=4)))  ",
                "|Ω|/|B_R| = $(round(fraction, digits=3))  FW gap = $(round(info.gap, sigdigits=2))  ",
                "λ(P) ∈ [$(round(λ[1], sigdigits=3)), $(round(λ[2], sigdigits=3))]")
        if isnothing(best) || fraction > best.fraction
            best = (γ=γ, P=P, cstar=level.cstar, chat=level.chat, cap=level.cap, fraction=fraction,
                    V=x -> V(x ./ R), Vdot=x -> Vdot(x ./ R))
        end
    end
    println("Degree $(order): selected γ = $(round(best.γ, sigdigits=3)), c* = $(round(best.cstar, sigdigits=4)), ",
            "|Ω|/|B_R| = $(round(best.fraction, digits=3))")
    return best, sweep
end

"""
    true_doa(f, xlims, ylims; width=0.05, embed, tf=30, dt=0.01, τconv=0.1) → (xs, ys, mask)

Reference stability region on a grid of spacing `width`: `mask[i, j]` is true
when the trajectory from `embed(xs[i], ys[j])` ends within `τconv` of the
origin. `embed` places a grid node in the state space, e.g. on a coordinate
plane of a 3D system.
"""
function true_doa(f, xlims, ylims; width=0.05, embed=(a, b) -> [a, b], tf=30.0, dt=0.01, τconv=0.1)
    xs, ys = range(xlims..., step=width), range(ylims..., step=width)
    mask = [converges(f, embed(a, b); tf=tf, dt=dt, τconv=τconv) for a in xs, b in ys]
    return xs, ys, mask
end

"""
    save_results(name; settings, orders, estimates, sweeps, N, truths)

Write everything the figures need to data/<name>/: `settings.csv` (key, value),
`summary.csv` (one row per degree), `gram_degree<d>.csv` (scaled coordinates),
`sweep.csv` (every γ of every degree), and the reference regions, as
`truth_<k>.csv` 0/1 masks with their grid in `truth_grid.csv`, or as a closed
boundary in `truth_boundary.csv`.
"""
function save_results(name; settings, orders, estimates, sweeps, N, truths)
    dir = joinpath(@__DIR__, "data", name)
    mkpath(dir)
    writedlm(joinpath(dir, "settings.csv"), [first.(settings) last.(settings)], ',')
    summary = reduce(vcat, [[d e.γ e.cstar e.chat e.cap e.fraction N] for (d, e) in zip(orders, estimates)])
    writedlm(joinpath(dir, "summary.csv"), [["degree" "gamma" "cstar" "chat" "cap" "fraction" "N"]; summary], ',')
    for (d, e) in zip(orders, estimates)
        writedlm(joinpath(dir, "gram_degree$(d).csv"), e.P, ',')
    end
    writedlm(joinpath(dir, "sweep.csv"), [SWEEP_HEADER; reduce(vcat, sweeps)], ',')
    if truths isa AbstractVector{<:Point2}
        writedlm(joinpath(dir, "truth_boundary.csv"), [getindex.(truths, 1) getindex.(truths, 2)], ',')
    else
        writedlm(joinpath(dir, "truth_grid.csv"), collect(truths[1][1]), ',')
        for (k, (xs, ys, mask)) in enumerate(truths)
            @assert xs == ys == truths[1][1] "All reference grids must be the same square grid."
            writedlm(joinpath(dir, "truth_$(k).csv"), Int.(mask), ',')
        end
    end
    @info "Saved the results to $(dir)"
end
