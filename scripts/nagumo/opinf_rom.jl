"""
Linear-quadratic-cubic OpInf reduced models of the bistable Nagumo equation

    u_t = ν u_xx + u(u - a)(1 - u),   x ∈ (0, L),   u(0,t) = u(L,t) = 0.

The script generates FOM trajectories, builds the POD basis, learns OpInf ROMs
of dimension r = rmin:rmax with Tikhonov parameters selected on held-out
validation trajectories, verifies them against the projection error and the
intrusive Galerkin ROM on test trajectories, and saves the basis and the
selected operators for the stability analysis in `lyapinf_rom.jl`.

Run from the repository root:
    julia --project=scripts scripts/nagumo/opinf_rom.jl
"""

## Packages
using CairoMakie
using DelimitedFiles
using LinearAlgebra
using Random

include("utilities.jl")

PLOTDIR = joinpath(@__DIR__, "plots"); mkpath(PLOTDIR)
DATADIR = joinpath(@__DIR__, "data"); mkpath(DATADIR)

## Settings
Ω = (0.0, 20.0)       # spatial domain
T = (0.0, 40.0)       # time horizon
Nx = 2^7              # grid points
dt = 1e-2             # time step
ν = 1.0               # diffusion
a = 0.3               # threshold parameter (a < 1/2 for bistability on a Dirichlet domain)

rmin, rmax = 2, 10    # reduced dimensions
DS = 5                # temporal downsampling of the regression data
r_save = (2, 5, 9)    # dimensions whose operators are saved for the stability analysis

# Tikhonov grid (λA for the linear operator, λnl shared by the quadratic and cubic operators)
λA_grid = (0.0, 1e-6, 1e-4, 1e-2)
λnl_grid = (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)

## Full-order model
fom = NagumoFOM(; Ω, T, Nx, dt, ν, a)
x = fom.model.xspan
t = fom.model.tspan
n = fom.model.spatial_dim
@info "FOM: n = $n, K = $(length(t)) time steps"

## Trajectory data
ics_train, labels_train = training_ICs(fom; seed=1)
ics_val = random_ICs(fom; nbumps=10, nsines=4, seed=2)
ics_test = random_ICs(fom; nbumps=10, nsines=4, seed=3)

Us_train = generate_trajectories(fom, ics_train; desc="Training trajectories ")
Us_val = generate_trajectories(fom, ics_val; desc="Validation trajectories")
Us_test = generate_trajectories(fom, ics_test; desc="Test trajectories      ")
@info "Training trajectories: $(count(escaped, Us_train)) of $(length(Us_train)) excite the plateau"
@info "Test trajectories:     $(count(escaped, Us_test)) of $(length(Us_test)) excite the plateau"

# Regression data (downsampled in time) with exact time derivatives from the FOM right-hand side
X = reduce(hcat, (U[:, 1:DS:end] for U in Us_train))
R = fom_rhs(fom, X)
@info "Regression data: $(size(X, 2)) snapshots"

## POD
svdX = svd(X)
V = svdX.U[:, 1:rmax]
S = svdX.S
@info "Retained energy at r = 9: $(round(sum(S[1:9] .^ 2) / sum(S .^ 2), digits=8))"

## ROMs over the reduced dimension
rs = rmin:rmax
err = Dict(name => fill(NaN, length(rs)) for name in
           ("projection", "intrusive train", "intrusive test", "OpInf train", "OpInf test"))
nfail = Dict("intrusive" => zeros(Int, length(rs)), "OpInf" => zeros(Int, length(rs)))
λ_selected = Dict{Int,Tuple{Float64,Float64}}()
ops = Dict{Int,Operators}()

for (i, r) in enumerate(rs)
    Vr = V[:, 1:r]
    Q, Qdot = Vr' * X, Vr' * R

    # Projection error (lower bound for any ROM on this basis)
    err["projection"][i] = projection_error(Vr, Us_test)

    # Intrusive Galerkin ROM
    Ahat_int, g_int = galerkin_rom(fom, Vr)
    err["intrusive train"][i], _ = rom_state_error(Ahat_int, g_int, Vr, Us_train, t)
    err["intrusive test"][i], nfail["intrusive"][i] = rom_state_error(Ahat_int, g_int, Vr, Us_test, t)

    # OpInf ROM: Tikhonov parameters selected by the validation error
    best = (Inf, nothing, (0.0, 0.0))
    for λA in λA_grid, λnl in λnl_grid
        op = opinf(Q, Qdot; λA, λ2=λnl, λ3=λnl)
        e_val, nf = rom_state_error(op.A, polynomial_nl(op), Vr, Us_val, t)
        score = nf > 0 ? Inf : e_val
        score < best[1] && (best = (score, op, (λA, λnl)))
    end
    if isnothing(best[2])
        @warn "r = $r: every regularization choice produced an unstable ROM on the validation set"
        continue
    end
    op = best[2]
    ops[r] = op
    λ_selected[r] = best[3]
    err["OpInf train"][i], _ = rom_state_error(op.A, polynomial_nl(op), Vr, Us_train, t)
    err["OpInf test"][i], nfail["OpInf"][i] = rom_state_error(op.A, polynomial_nl(op), Vr, Us_test, t)

    @info "r = $r" projection = err["projection"][i] intrusive_test = err["intrusive test"][i] opinf_test = err["OpInf test"][i] λ = best[3] opinf_failures = nfail["OpInf"][i]
end

## Save the models and the errors
save_roms(DATADIR, V, S, Dict(r => ops[r] for r in r_save))
open(joinpath(DATADIR, "state_errors.csv"), "w") do io
    names = ["r", "projection", "intrusive_train", "intrusive_test", "opinf_train", "opinf_test", "lambda_A", "lambda_nl"]
    writedlm(io, permutedims(names), ',')
    for (i, r) in enumerate(rs)
        λA, λnl = get(λ_selected, r, (NaN, NaN))
        writedlm(io, permutedims([r, err["projection"][i], err["intrusive train"][i], err["intrusive test"][i],
                                  err["OpInf train"][i], err["OpInf test"][i], λA, λnl]), ',')
    end
end

## Plots
fig = plot_spectral_decay(S, rs, err; rmark=9)
save(joinpath(PLOTDIR, "spectral_decay.png"), fig; px_per_unit=3)
save(joinpath(PLOTDIR, "spectral_decay.pdf"), fig)

# One decaying and one escaping test trajectory of the r = 9 model
let r = 9, Vr = V[:, 1:9], op = ops[9]
    for (i, tag) in ((findfirst(U -> !escaped(U), Us_test), "decay"), (findfirst(escaped, Us_test), "escape"))
        isnothing(i) && continue
        U = Us_test[i]
        Q, ok = integrate_rom(op.A, polynomial_nl(op), Vr' * U[:, 1], t)
        ok || (@warn "ROM r = $r blew up on test trajectory $i"; continue)
        figff = plot_flowfields(x, t, U, Vr * Q; title="(test, $tag, r = $r)")
        save(joinpath(PLOTDIR, "flowfield_r$(r)_$(tag).png"), figff; px_per_unit=2)
        @info "r = $r, test trajectory $i ($tag): relative error $(round(rel_error(U, Vr * Q), sigdigits=3))"
    end
end
