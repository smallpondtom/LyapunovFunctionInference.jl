# Van der Pol oscillator: infer quadratic, quartic, sextic, and octic,
# SOS Lyapunov functions with LyapInf and estimate the corresponding domains of
# attraction using Monte Carlo (sampling with memory).

## Packages
using CairoMakie
using Kronecker
using LinearAlgebra
using LyapunovFunctionInference
using UniqueKronecker
const LFI = LyapunovFunctionInference

## Helper functions
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")
include("helper_functions/generate_ic.jl")
include("helper_functions/routines.jl")

## Constants
SAVEFIG = true
PLOTDIR = joinpath(@__DIR__, "plot", "van_der_pol")
μ = 1.0                    # nonlinearity parameter
ORDERS = (2, 4, 6, 8)      # degrees of the SOS Lyapunov function ansatz
LABELS = Dict(2 => "quadratic", 4 => "quartic", 6 => "sextic", 8 => "octic")
# Auxiliary function scaling γ (Q = γI), selected by sweeping γ ∈ [1e-3, 10]
# and retaining the value producing the largest estimated DoA area (fraction of
# the true DoA covered by {V ≤ c*}). The octic peaks on a plateau γ ∈
# [0.04, 0.055] (~84% coverage) and the decic at γ ∈ [0.1, 0.3] (~73%).
GAMMAS = Dict(2 => 2.0, 4 => 0.1, 6 => 0.1, 8 => 0.05)

## Routine functions
# Boundary of the DoA of the time-reversed Van der Pol oscillator: the limit
# cycle of the forward-time system.
function vdp_limit_cycle(μ; u0=[2.0, 0.0], tspan=(0.0, 100.0), dt=0.01)
    function van_der_pol!(du, u, p, t)
        x, y = u
        du[1] = y
        du[2] = p * (1 - x^2) * y - x
    end
    prob = ODEProblem(van_der_pol!, u0, tspan, μ)
    sol = solve(prob, Tsit5(), saveat=dt)
    x_data, y_data = sol[1, :], sol[2, :]
    return hcat(x_data, y_data), [(x_data[i], y_data[i]) for i in eachindex(x_data)]
end

# Infer the SOS Lyapunov function of degree `order` and estimate the DoA level
function infer_sos_doa(X, Xdot, order, γ, fsys; ns=1e5, bounds=(-3.0, 3.0))
    P, Q, _, _ = infer_lyapunov(X, Xdot; polynomial_order=order, Qi=γ * 1.0I(2))
    V, Vdot = LFI.sos_lyapunov_functions(P, 2; f=fsys)
    doa = estimate_doa(V, Vdot, 2, bounds; ns=ns, P=(order == 2 ? P : nothing))
    return (P=P, Q=Q, V=V, Vdot=Vdot, doa...)
end

## Analytical DoA
limit_cycle, poly_points = vdp_limit_cycle(μ)

## Generate data
ops = VanDerPol_cubic(μ)  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=10,              # number of initial conditions
    ti=0.0, tf=5.0,         # initial and final time
    dt=0.01,                # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="C",         # model type
    keep_unstable=false,
    filter_tol=3,
    approx_derivative=false,
)
# Initial conditions on a circle of radius 1.5 (all inside the true DoA)
datasetting.ICs, datasetting.num_ic = radial_ic(1.5, datasetting.num_ic)
X, Xdot = generate_data(datasetting, ops)
@info "Total number of data points: $(size(X,2))"

# Black-box dynamics used only to evaluate V̇ during the Monte Carlo sampling
fsys = model_dynamics(ops, datasetting.model_type)

## Infer the SOS Lyapunov functions and estimate the DoAs
results = Dict{Int,Any}()
for order in ORDERS
    @info "Inferring the SOS Lyapunov function of degree $(order)..."
    results[order] = infer_sos_doa(X, Xdot, order, GAMMAS[order], fsys)
    println("Degree $(order): optimal max level surface c* = ", results[order].cstar)
end

## Level-surface radii (quadratic ansatz only)
ρskp, _ = LFI.skp_levelsurface(results[2].P, ops.A, A3=ops.A3, dims=(1, 3))
print_doa_summary(results[2]; ρskp=ρskp)

## Plot the level surface convergence and estimated DoA for each degree
for order in ORDERS
    res = results[order]
    fig1 = plot_cstar_convergence(res.call)
    display(fig1)

    fig2 = plot_doa_results2(
        ops, res.cstar, res.x_sample, res.V, res.Vdot, (-3.5, 3.5), (-3.5, 3.5);
        meshsize=1e-2, ax2title="Van der Pol ($(LABELS[order]))", dims="C",
        with_samples=false, with_training_data=false, training_data=X,
        analytical_doa=limit_cycle, poly_points=poly_points,
        with_Vdot_area=false, with_streamplot=true,
        with_colorbar=false, with_ball=false
    )
    display(fig2)

    SAVEFIG && save_figures(PLOTDIR,
        "cstar_convergence_$(LABELS[order]).png" => fig1,
        "estimated_doa_results_$(LABELS[order]).png" => fig2,
    )
end

## Combined 1-by-4 DoA comparison (quadratic | quartic | sextic | octic )
fig3 = plot_doa_grid(
    ops,
    [results[o].cstar for o in ORDERS],
    [results[o].V for o in ORDERS],
    (-3.5, 3.5), (-3.5, 3.5);
    titles=[uppercasefirst(LABELS[o]) for o in ORDERS], dims="C",
    analytical_doa=limit_cycle, poly_points=poly_points,
)
display(fig3)
SAVEFIG && save_figures(PLOTDIR, "estimated_doa_comparison.png" => fig3)
