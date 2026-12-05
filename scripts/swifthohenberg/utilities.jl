"""
Utilities for the subcritical Swift-Hohenberg (SH23) OpInf study: full-order
model (FOM) data, operator inference (OpInf), reduced-order model (ROM) time
integration, error metrics, and plotting helpers shared by the scripts in this
folder. The structure follows scripts/nagumo/utilities.jl function for
function; only the model, the initial-condition families and the escape test
differ.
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
Full-order SH23 model, u_t = r u - (1 + ∂ₓ²)² u + b u² - u³, on a periodic
uniform grid from PolynomialModelReductionDataset.jl: its finite-difference
linear operator `A` (pentadiagonal circulant) and the factors of the
Crank-Nicolson step. The grid spacing is Δx = L/Nx so that the discrete
period equals L and a domain of length 2πm holds exactly m critical
wavelengths.
"""
struct SwiftHohenbergFOM
    model::pomoreda.SwiftHohenbergModel
    A::Matrix{Float64}
    ImA::LU{Float64,Matrix{Float64}}   # I - Δt/2 A, factorized
    IpA::Matrix{Float64}               # I + Δt/2 A
    r::Float64
    b::Float64
end

function SwiftHohenbergFOM(; Ω=(0.0, 4π), T=(0.0, 60.0), Nx=2^6, dt=1e-2, r=-0.2, b=1.8)
    model = pomoreda.SwiftHohenbergModel(
        spatial_domain=Ω, time_domain=T, Δx=(Ω[2] - Ω[1]) / Nx, Δt=dt,
        params=Dict(:r => r, :b => b), BC=:periodic,
    )
    A = Matrix{Float64}(model.finite_diff_model(model, model.params)[1])
    return SwiftHohenbergFOM(model, A, lu(I - dt / 2 .* A), Matrix(I + dt / 2 .* A), r, b)
end

"Reaction term b u² - u³ evaluated pointwise."
reaction(fom::SwiftHohenbergFOM, u) = fom.b .* u .^ 2 .- u .^ 3

"""
Integrate the FOM from `u0` over the model's time grid with Crank-Nicolson
for the linear operator and Adams-Bashforth 2 for the reaction (explicit
Euler at the first step), the scheme of `integrate_model_fast` in
PolynomialModelReductionDataset.jl with the reaction term evaluated pointwise.
"""
function simulate(fom::SwiftHohenbergFOM, u0::AbstractVector)
    t = fom.model.tspan
    Δt = t[2] - t[1]
    U = zeros(length(u0), length(t))
    U[:, 1] = u0
    g_prev = reaction(fom, u0)
    for j in 2:length(t)
        u = @view U[:, j-1]
        gu = reaction(fom, u)
        rhs = fom.IpA * u .+ (j == 2 ? Δt .* gu : 1.5Δt .* gu .- 0.5Δt .* g_prev)
        U[:, j] = fom.ImA \ rhs
        g_prev = gu
    end
    return U
end

"""
Right-hand side of the semi-discrete FOM evaluated column-wise on a snapshot
matrix, u̇ = A u + b u² - u³, equal to A u + F (u ⊘ u) + E (u ⊘ u ⊘ u)
without forming the Kronecker products.
"""
fom_rhs(fom::SwiftHohenbergFOM, X::AbstractMatrix) = fom.A * X .+ reaction(fom, X)

"""
Did the trajectory end on the periodic pattern (true) or at zero (false)?
The pattern has amplitude ≈ 1.5 at r = -0.2, b = 1.8, so the threshold 0.5
separates the two attractors with a wide margin.
"""
escaped(U::AbstractMatrix) = maximum(abs, U[:, end]) > 0.5

## Initial conditions
#
# All initial conditions are mirror-symmetric about the domain center x_c,
# u(x_c + s) = u(x_c - s). SH23 preserves this subspace (the grid point x_c
# maps the grid onto itself under the reflection), so every trajectory, the POD
# basis and the ROMs stay in it. This removes the continuous translation
# symmetry of the periodic problem: with packets at arbitrary positions the
# pattern can settle at any phase, a small phase error of a ROM gives an O(1)
# relative error, and OpInf ROMs of the same data were unstable for most r.

"""
Wave packet A cos(x - x_c) exp(-((x - x_c)/w)²) of the critical wavenumber
k = 1 with a Gaussian envelope of width `w`, centered on the domain, the analog
of the Gaussian bumps of the Nagumo study: narrow packets carry off-critical
(damped) wavenumbers and need larger amplitudes to excite the pattern.
"""
wave_packet(x, A, w, xc) = A .* cos.(x .- xc) .* exp.(-((x .- xc) ./ w) .^ 2)

"Random mirror-symmetric superposition of the first `kmax` periodic Fourier modes, cos(2πk(x - x_c)/L)."
function fourier_combo(x, L, xc, rng; kmax=4, amp=0.4)
    c = amp .* (2 .* rand(rng, kmax) .- 1)
    return sum(c[k] .* cos.(2π * k .* (x .- xc) ./ L) for k in 1:kmax)
end

"Random centered wave packet with amplitude and envelope width drawn uniformly."
function random_packet(x, xc, rng; A=(0.2, 1.2), w=(1.5, 4.0))
    return wave_packet(x, rand(rng) * (A[2] - A[1]) + A[1], rand(rng) * (w[2] - w[1]) + w[1], xc)
end

"Center of the spatial domain (a grid point, so the mirror symmetry is exact on the grid)."
domain_center(fom) = 0.5 * (fom.model.spatial_domain[1] + fom.model.spatial_domain[2])

"""
    fom_threshold(fom, w; lo, hi, iters) → A*

Threshold amplitude of the centered wave packets of envelope width `w`, by
bisection on the FOM: packets above A* excite the periodic pattern, packets
below decay to zero.
"""
function fom_threshold(fom::SwiftHohenbergFOM, w::Real; lo=0.0, hi=2.0, iters=12)
    x, xc = fom.model.xspan, domain_center(fom)
    for _ in 1:iters
        mid = 0.5 * (lo + hi)
        escaped(simulate(fom, wave_packet(x, mid, w, xc))) ? (hi = mid) : (lo = mid)
    end
    return 0.5 * (lo + hi)
end

"""
Training initial conditions: a grid of centered wave packets straddling the
threshold, critical modes ±A cos(x - x_c) (crest or trough at the center),
random mirror-symmetric Fourier superpositions, and two packets bracketing the
threshold amplitude so that the data visit the neighborhood of the edge state.
"""
function training_ICs(fom::SwiftHohenbergFOM; seed=1)
    x, xc = fom.model.xspan, domain_center(fom)
    L = fom.model.spatial_domain[2] - fom.model.spatial_domain[1]
    rng = MersenneTwister(seed)
    ics = Vector{Vector{Float64}}()
    labels = String[]

    for w in (1.5, 2.75, 4.0), A in (0.3, 0.5, 0.7, 0.9, 1.1, 1.3)
        push!(ics, wave_packet(x, A, w, xc)); push!(labels, "packet A=$A w=$w")
    end
    for A in (0.2, -0.3, 0.5, -0.7)
        push!(ics, A .* cos.(x .- xc)); push!(labels, "critical mode A=$A")
    end
    for k in 1:8
        push!(ics, fourier_combo(x, L, xc, rng)); push!(labels, "Fourier combo $k")
    end
    Astar = fom_threshold(fom, 2.75)
    for f in (0.97, 1.03)
        push!(ics, wave_packet(x, f * Astar, 2.75, xc)); push!(labels, "near-threshold A=$(round(f*Astar, digits=3)) w=2.75")
    end
    return ics, labels
end

"Held-out initial conditions (validation or test) drawn at random."
function random_ICs(fom::SwiftHohenbergFOM; npackets=10, nfourier=4, seed=2)
    x, xc = fom.model.xspan, domain_center(fom)
    L = fom.model.spatial_domain[2] - fom.model.spatial_domain[1]
    rng = MersenneTwister(seed)
    ics = Vector{Vector{Float64}}()
    for _ in 1:npackets
        push!(ics, random_packet(x, xc, rng))
    end
    for _ in 1:nfourier
        push!(ics, fourier_combo(x, L, xc, rng))
    end
    return ics
end

"Simulate the FOM from every initial condition in `ics`."
function generate_trajectories(fom::SwiftHohenbergFOM, ics; desc="Simulating FOM")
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
function galerkin_rom(fom::SwiftHohenbergFOM, Vr::AbstractMatrix)
    Ahat = Vr' * fom.A * Vr
    g = q -> Vr' * reaction(fom, Vr * q)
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

"FOM, ROM and absolute error heatmaps for one trajectory (diverging colormap: the SH23 field is signed)."
function plot_flowfields(x, t, U, Uhat; title="", DS=10)
    with_theme(theme_latexfonts()) do
        fig = Figure(size=(1400, 420), fontsize=22)
        idx = 1:DS:length(t)
        m = max(maximum(abs, U), maximum(abs, Uhat))
        ax1 = Axis(fig[1, 1], xlabel=L"x", ylabel=L"t", title="FOM " * title)
        hm1 = heatmap!(ax1, x, t[idx], U[:, idx], colorrange=(-m, m), colormap=:balance)
        ax2 = Axis(fig[1, 2], xlabel=L"x", ylabel=L"t", title="OpInf ROM")
        heatmap!(ax2, x, t[idx], Uhat[:, idx], colorrange=(-m, m), colormap=:balance)
        Colorbar(fig[1, 3], hm1)
        ax3 = Axis(fig[1, 4], xlabel=L"x", ylabel=L"t", title="absolute error")
        hm3 = heatmap!(ax3, x, t[idx], abs.(U[:, idx] - Uhat[:, idx]), colormap=:magma)
        Colorbar(fig[1, 5], hm3)
        return fig
    end
end
