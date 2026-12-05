"""
Utilities for the bistable Nagumo OpInf study: full-order model (FOM) data,
operator inference (OpInf), reduced-order model (ROM) time integration, error
metrics, and plotting helpers shared by the scripts in this folder.
"""

using LinearAlgebra
using Random
using CairoMakie
using DelimitedFiles
using ProgressMeter
using UniqueKronecker
using LyapunovFunctionInference: Operators
using PolynomialModelReductionDataset
const pomoreda = PolynomialModelReductionDataset

## Full-order model

"""
Full-order Nagumo model on a uniform grid with homogeneous Dirichlet
boundaries from PolynomialModelReductionDataset.jl: its finite-difference
diffusion operator `A` and the factors of the Crank-Nicolson step.
"""
struct NagumoFOM
    model::pomoreda.NagumoModel
    A::Matrix{Float64}
    ImA::LU{Float64,Matrix{Float64}}   # I - Δt/2 A, factorized
    IpA::Matrix{Float64}               # I + Δt/2 A
    ν::Float64
    a::Float64
end

function NagumoFOM(; Ω=(0.0, 20.0), T=(0.0, 40.0), Nx=2^7, dt=1e-2, ν=1.0, a=0.3)
    model = pomoreda.NagumoModel(
        spatial_domain=Ω, time_domain=T, Δx=((Ω[2] - Ω[1]) + 1 / Nx) / Nx, Δt=dt,
        params=Dict(:ν => ν, :a => a), BC=:dirichlet,
    )
    A = Matrix{Float64}(model.finite_diff_model(model, model.params)[1])
    return NagumoFOM(model, A, lu(I - dt / 2 .* A), Matrix(I + dt / 2 .* A), ν, a)
end

"""
Integrate the FOM from `u0` over the model's time grid with Crank-Nicolson
for the diffusion and Adams-Bashforth 2 for the reaction (explicit Euler at
the first step), the scheme of `integrate_model_fast` in
PolynomialModelReductionDataset.jl with the reaction term evaluated pointwise.
"""
function simulate(fom::NagumoFOM, u0::AbstractVector)
    t = fom.model.tspan
    Δt = t[2] - t[1]
    g(u) = (1 + fom.a) .* u .^ 2 .- u .^ 3
    U = zeros(length(u0), length(t))
    U[:, 1] = u0
    g_prev = g(u0)
    for j in 2:length(t)
        u = @view U[:, j-1]
        gu = g(u)
        rhs = fom.IpA * u .+ (j == 2 ? Δt .* gu : 1.5Δt .* gu .- 0.5Δt .* g_prev)
        U[:, j] = fom.ImA \ rhs
        g_prev = gu
    end
    return U
end

"""
Right-hand side of the semi-discrete FOM evaluated column-wise on a snapshot
matrix, u̇ = A u + (1+a) u² - u³, equal to A u + F (u ⊘ u) + E (u ⊘ u ⊘ u)
without forming the Kronecker products.
"""
fom_rhs(fom::NagumoFOM, X::AbstractMatrix) = fom.A * X .+ (1 + fom.a) .* X .^ 2 .- X .^ 3

"Did the trajectory end on the excited plateau (true) or at zero (false)?"
escaped(U::AbstractMatrix) = maximum(U[:, end]) > 0.5

## Initial conditions

gaussian_bump(x, A, w, x0) = A .* exp.(-((x .- x0) ./ w) .^ 2)

"Random superposition of the first `nmodes` Dirichlet sine modes."
function sine_combo(x, L, rng; nmodes=3, amp=0.8)
    c = amp .* (2 .* rand(rng, nmodes) .- 1)
    return sum(c[k] .* sin.(k * π .* x ./ L) for k in 1:nmodes)
end

"Random Gaussian bump with amplitude, width and center drawn uniformly."
function random_bump(x, rng; A=(0.1, 1.2), w=(1.0, 6.0), x0=(6.0, 14.0))
    return gaussian_bump(x, rand(rng) * (A[2] - A[1]) + A[1],
                            rand(rng) * (w[2] - w[1]) + w[1],
                            rand(rng) * (x0[2] - x0[1]) + x0[1])
end

"""
    fom_threshold(fom, w; xc, lo, hi, iters) → A*

Threshold amplitude of the centered Gaussian bumps A exp(-((x - xc)/w)²) of
width `w`, by bisection on the FOM: bumps above A* excite the plateau, bumps
below decay to zero.
"""
function fom_threshold(fom::NagumoFOM, w::Real; xc=nothing, lo=0.0, hi=2.0, iters=12)
    x = fom.model.xspan
    xc = isnothing(xc) ? 0.5 * (fom.model.spatial_domain[1] + fom.model.spatial_domain[2]) : xc
    for _ in 1:iters
        mid = 0.5 * (lo + hi)
        escaped(simulate(fom, gaussian_bump(x, mid, w, xc))) ? (hi = mid) : (lo = mid)
    end
    return 0.5 * (lo + hi)
end

"""
Training initial conditions: a grid of centered Gaussian bumps straddling the
threshold, a few off-center bumps, random sine superpositions, and two bumps
bracketing the threshold amplitude so that the data visit the neighborhood of
the critical nucleus.
"""
function training_ICs(fom::NagumoFOM; seed=1)
    x = fom.model.xspan
    L = fom.model.spatial_domain[2]
    xc = 0.5 * (fom.model.spatial_domain[1] + L)
    rng = MersenneTwister(seed)
    ics = Vector{Vector{Float64}}()
    labels = String[]

    for w in (1.5, 3.0, 5.0), A in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
        push!(ics, gaussian_bump(x, A, w, xc)); push!(labels, "bump A=$A w=$w")
    end
    for x0 in (7.0, 13.0), A in (0.5, 1.0)
        push!(ics, gaussian_bump(x, A, 3.0, x0)); push!(labels, "bump A=$A w=3 x0=$x0")
    end
    for k in 1:8
        push!(ics, sine_combo(x, L, rng)); push!(labels, "sine combo $k")
    end
    Astar = fom_threshold(fom, 3.0)
    for f in (0.97, 1.03)
        push!(ics, gaussian_bump(x, f * Astar, 3.0, xc)); push!(labels, "near-threshold A=$(round(f*Astar, digits=3)) w=3")
    end
    return ics, labels
end

"Held-out initial conditions (validation or test) drawn at random."
function random_ICs(fom::NagumoFOM; nbumps=10, nsines=4, seed=2)
    x = fom.model.xspan
    L = fom.model.spatial_domain[2]
    rng = MersenneTwister(seed)
    ics = Vector{Vector{Float64}}()
    for _ in 1:nbumps
        push!(ics, random_bump(x, rng))
    end
    for _ in 1:nsines
        push!(ics, sine_combo(x, L, rng))
    end
    return ics
end

"Simulate the FOM from every initial condition in `ics`."
function generate_trajectories(fom::NagumoFOM, ics; desc="Simulating FOM")
    Us = Vector{Matrix{Float64}}(undef, length(ics))
    @showprogress desc = desc for (i, u0) in enumerate(ics)
        Us[i] = simulate(fom, u0)
    end
    return Us
end

## Operator inference

"""
    opinf(Q, Qdot; λA, λ2, λ3) → Operators

Operator inference (Peherstorfer and Willcox 2016) of the linear-quadratic-cubic
reduced model

    q̇ = Â q + F̂ (q ⊘ q) + Ê (q ⊘ q ⊘ q)

from the reduced snapshots `Q` (r × K) and their time derivatives `Qdot`, with
⊘ the non-redundant Kronecker product. The operators solve the
Tikhonov-regularized least-squares problem

    min ‖D' O' - Qdot'‖²_F + ‖Λ^{1/2} O'‖²_F,   D = [Q; Q^{⊘2}; Q^{⊘3}],  O = [Â F̂ Ê],

with Λ = diag(λA I, λ2 I, λ3 I), solved by QR on the augmented system.
"""
function opinf(Q::AbstractMatrix, Qdot::AbstractMatrix; λA=0.0, λ2=0.0, λ3=0.0)
    r = size(Q, 1)
    s2, s3 = binomial(r + 1, 2), binomial(r + 2, 3)
    D = vcat(Q, unique_kron_snapshot_matrix(Q, 2), unique_kron_snapshot_matrix(Q, 3))
    Λ = Diagonal(sqrt.(vcat(fill(λA, r), fill(λ2, s2), fill(λ3, s3))))
    O = Matrix((vcat(Matrix(D'), Λ) \ vcat(Matrix(Qdot'), zeros(size(D, 1), r)))')
    return Operators(A=O[:, 1:r], A2u=O[:, r+1:r+s2], A3u=O[:, r+s2+1:end])
end

"Nonlinear part of an operator set in non-redundant Kronecker form."
polynomial_nl(op::Operators) = q -> op.A2u * ⊘(q, 2) + op.A3u * ⊘(q, 3)

"Right-hand side f(q) of a reduced model."
rom_rhs(op::Operators) = q -> op.A * q + op.A2u * ⊘(q, 2) + op.A3u * ⊘(q, 3)

## Reduced-model integration and errors

"""
    integrate_rom(Ahat, g, q0, tspan; blowup=1e3) → (Q, ok)

Crank-Nicolson (linear) / Adams-Bashforth 2 (nonlinear) time stepping of the
reduced model q̇ = Âq + g(q) on the uniform time grid `tspan`, the scheme of
the FOM solver. `ok` is false if the integration blew up; the remaining columns
are then NaN.
"""
function integrate_rom(Ahat::AbstractMatrix, g::Function, q0::AbstractVector, tspan::AbstractVector;
                       blowup::Real=1e3)
    r = length(q0)
    K = length(tspan)
    Δt = tspan[2] - tspan[1]
    Q = fill(NaN, r, K)
    Q[:, 1] = q0
    ImA = inv(Matrix(I - Δt / 2 * Ahat))
    IpA = Matrix(I + Δt / 2 * Ahat)
    g_prev = nothing
    for j in 2:K
        q = Q[:, j-1]
        gq = g(q)
        rhs = IpA * q + (g_prev === nothing ? Δt * gq : 1.5Δt * gq - 0.5Δt * g_prev)
        qn = ImA * rhs
        if !all(isfinite, qn) || norm(qn) > blowup
            return Q, false
        end
        Q[:, j] = qn
        g_prev = gq
    end
    return Q, true
end

"""
Galerkin (intrusive) reduced model with the reaction term evaluated pointwise
on the lifted state and projected back. Returns the reduced linear operator
and the nonlinear map.
"""
function galerkin_rom(fom::NagumoFOM, Vr::AbstractMatrix)
    Ahat = Vr' * fom.A * Vr
    g = q -> begin
        u = Vr * q
        Vr' * ((1 + fom.a) .* u .^ 2 .- u .^ 3)
    end
    return Ahat, g
end

rel_error(U, Uhat) = norm(U - Uhat) / norm(U)

"""
    rom_state_error(Ahat, g, Vr, Us, tspan) → (mean error, failures)

Mean relative state error of a reduced model over the FOM trajectories `Us`,
integrating the ROM from the projected initial condition of each. Blown-up
integrations count as failures and are excluded from the mean.
"""
function rom_state_error(Ahat, g, Vr, Us, tspan)
    errs = Float64[]
    nfail = 0
    for U in Us
        Q, ok = integrate_rom(Ahat, g, Vr' * U[:, 1], tspan)
        ok ? push!(errs, rel_error(U, Vr * Q)) : (nfail += 1)
    end
    return (isempty(errs) ? NaN : sum(errs) / length(errs)), nfail
end

"Mean projection error of a set of trajectories onto `Vr`."
projection_error(Vr, Us) = sum(rel_error(U, Vr * (Vr' * U)) for U in Us) / length(Us)

## Saving and loading the reduced models

"Save the POD basis, the singular values, and the operators of the ROMs to `datadir`."
function save_roms(datadir, V, S, ops::Dict{Int,Operators})
    writedlm(joinpath(datadir, "pod_basis.csv"), V, ',')
    writedlm(joinpath(datadir, "singular_values.csv"), S, ',')
    for (r, op) in ops
        writedlm(joinpath(datadir, "rom_r$(r)_A.csv"), op.A, ',')
        writedlm(joinpath(datadir, "rom_r$(r)_A2u.csv"), op.A2u, ',')
        writedlm(joinpath(datadir, "rom_r$(r)_A3u.csv"), op.A3u, ',')
    end
end

"Load the operators of the ROM of dimension `r` saved by `save_roms`."
function load_rom(datadir, r)
    read(name) = Matrix{Float64}(readdlm(joinpath(datadir, "rom_r$(r)_$(name).csv"), ','))
    return Operators(A=read("A"), A2u=read("A2u"), A3u=read("A3u"))
end

## Plotting

const PLOT_FONTSIZE = 28

"""
    plot_spectral_decay(S, rs, err; rmark) → Figure

Normalized singular values of the snapshot matrix (left) and the relative
state errors of the ROMs over the reduced dimension (right), with `rmark`
marked by a dashed line.
"""
function plot_spectral_decay(S, rs, err; rmark, kmax=40, height=300)
    with_theme(theme_latexfonts()) do
        fig = Figure(fontsize=PLOT_FONTSIZE)
        ax1 = Axis(fig[1, 1], xlabel=L"index $k$", ylabel=L"\sigma_k \, / \, \sigma_1", yscale=log10,
                   width=480, height=height)
        k = 1:min(kmax, length(S))
        scatterlines!(ax1, k, S[k] ./ S[1], color=:black, markersize=14, linewidth=3.5)
        vlines!(ax1, [rmark], linestyle=:dash, color=:gray, linewidth=2)

        ax2 = Axis(fig[1, 2], xlabel=L"reduced dimension $r$", ylabel=L"mean relative state error$$",
                   yscale=log10, xticks=collect(rs), width=480, height=height)
        styles = [("projection", :black, :dot, :circle),
                  ("intrusive test", :gray, :solid, :rect),
                  ("OpInf train", :firebrick, :dash, :utriangle),
                  ("OpInf test", :firebrick, :solid, :utriangle)]
        for (name, c, ls, m) in styles
            label = name == "projection" ? "projection test" : name
            scatterlines!(ax2, collect(rs), err[name], label=label, color=c, linestyle=ls, marker=m,
                          markersize=16, linewidth=3.5)
        end
        vlines!(ax2, [rmark], linestyle=:dash, color=:gray, linewidth=2)
        axislegend(ax2, position=:lb, framevisible=false, labelsize=22, patchsize=(40,20))
        resize_to_layout!(fig)
        return fig
    end
end

"FOM, ROM and absolute error heatmaps for one trajectory."
function plot_flowfields(x, t, U, Uhat; title="", DS=10)
    with_theme(theme_latexfonts()) do
        fig = Figure(size=(1400, 420), fontsize=22)
        idx = 1:DS:length(t)
        clims = (min(minimum(U), minimum(Uhat)), max(maximum(U), maximum(Uhat)))
        ax1 = Axis(fig[1, 1], xlabel=L"x", ylabel=L"t", title="FOM " * title)
        hm1 = heatmap!(ax1, x, t[idx], U[:, idx], colorrange=clims)
        ax2 = Axis(fig[1, 2], xlabel=L"x", ylabel=L"t", title="OpInf ROM")
        heatmap!(ax2, x, t[idx], Uhat[:, idx], colorrange=clims)
        Colorbar(fig[1, 3], hm1)
        ax3 = Axis(fig[1, 4], xlabel=L"x", ylabel=L"t", title="absolute error")
        hm3 = heatmap!(ax3, x, t[idx], abs.(U[:, idx] - Uhat[:, idx]), colormap=:magma)
        Colorbar(fig[1, 5], hm3)
        return fig
    end
end
