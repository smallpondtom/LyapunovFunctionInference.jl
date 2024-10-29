"""
Two machine power system model
"""

##############
## Packages
##############
using CairoMakie
using Kronecker
using LinearAlgebra


################
## My modules
################
using LiftAndLearn
using LyapunovFunctionInference
using UniqueKronecker
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference


################
## My functions
################ 
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")
include("helper_functions/generate_ic.jl")


##########
## CONSTS
##########
SAVEFIG = true


#################
## Generate Data
#################
f = TwoMachinePowerSystem(π/8)  # Get the operators
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=30,              # number of initial conditions
    ti=0.0, tf=20.0,        # initial and final time
    dt=0.001,               # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="N",         # model type
    keep_unstable=true,
    filter_tol=3.0,
)
datasetting.ICs, datasetting.num_ic = square_ic(3.0, datasetting.num_ic)
X, Xdot = generate_data(datasetting, f)  # Generate the data
@info "Total number of data points: $(size(X,2))"


##############################
## Plot the data trajectories
##############################
fig0 = Figure()
ax = Axis(fig0[1, 1])
tspan = (datasetting.ti:datasetting.dt:datasetting.tf)[1:datasetting.DS:end]
lines!(ax, tspan, X[1,1:length(tspan)], color=:blue, linewidth=5)
lines!(ax, tspan, X[2,1:length(tspan)], color=:red, linewidth=5)
hidedecorations!(ax)
hidespines!(ax, :t, :r)
display(fig0)

# Phase portrait
fig1 = Figure()
ax = Axis(fig1[1, 1])
lines!(ax, X[1,1:length(tspan)], X[2,1:length(tspan)], linewidth=5)
hidedecorations!(ax)
hidespines!(ax, :t, :r)
display(fig1)


####################
## LyapInf settings
####################
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
)


###########################
## Infer Lyapunov function
###########################
# p = 2
P2, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.1I(2))

# p = 3
# lyapinf_options.polynomial_order = 3
# P3, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.1I(2))

# p = 4
# lyapinf_options.polynomial_order = 4
# P4, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Pi=1.0I(2), Qi=0.1I(2))


##############################
## Compute the surface levels
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)


####################################
## Sample the maximum level surface
####################################
# p = 2
V = (x) -> x' * P2 * x
Vdot = (x) -> 2*x' * P2 * f(x)
cstar, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e6, 2, (-3,3); method="memory", history=true,
)

# p = 3
# V = (x) -> x' * P3[1] * x + x' * P3[2] * vec(x ⊗ x)
# Vdot = (x) -> (vec(P3[1])' * ⊛(1.0I(2),x) + vec(P3[2])' * ⊛(1.0I(2),x,x)) * f(x)
# cstar, call, x_sample = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-3.0,3.0); method="memory", history=true
# )

# p = 4
# V = (x) -> x' * P4[1] * x + x' * P4[2] * vec(x ⊗ x) + x' * P4[3] * vec(x ⊗ x ⊗ x)
# Vdot = (x) -> (vec(P4[1])' * ⊛(1.0I(2),x) + vec(P4[2])' * ⊛(1.0I(2),x,x) + vec(P4[3])' * ⊛(1.0I(2),x,x,x)) * f(x)
# cstar, call, x_sample = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-3.0,3.0); method="memory", history=true
# )

# Print the results
ρstar = sqrt(cstar) * ρmin
println("Optimal max level surface: ", cstar)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar)


##########################################
## Plot surface level convergence and SoA
##########################################
fig2 = plot_cstar_convergence(call)
fig3 = plot_doa_results2(
    f, cstar, x_sample, V, Vdot, (-3,3), (-3,3);
    heatmap_lb=-3, meshsize=1e-2, ax2title="Two Machine Power System",
    with_samples=false, dims="N", with_Vdot_area=true,
    with_training_data=false, training_data=X,
    integration_params=(f, datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    sample_true_doa=true, rr=0.1, with_colorbar=false, sample_width=0.1, analytical_doa=1, with_ball=false
)
display(fig2)
display(fig3)


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/two_machine_power_sys/data.pdf", fig0)
    save("scripts/ODE/plot/two_machine_power_sys/phase_portrait.pdf", fig1)
    save("scripts/ODE/plot/two_machine_power_sys/cstar_convergence.png", fig2)
    save("scripts/ODE/plot/two_machine_power_sys/estimated_doa_results.png", fig3)
end

