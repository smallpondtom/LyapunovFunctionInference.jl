"""
Van der Pol oscillator Model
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


#############
## CONSTANTS
#############
SAMPLE = true


###########################
## Generate analytical DoA 
###########################
# Define the Van der Pol oscillator equations
function van_der_pol!(du, u, p, t)
    x, y = u
    μ = p
    du[1] = y
    du[2] = μ * (1 - x^2) * y - x
end

# Set parameters and initial conditions
μ = 1.0  # Nonlinearity parameter
u0 = [2.0, 0.0]  # Initial condition (x, y)

# Time span for the simulation
tspan = (0.0, 100.0)

# Define the problem
prob = ODEProblem(van_der_pol!, u0, tspan, μ)

# Solve the problem
sol = solve(prob, Tsit5(), saveat=0.01)

# Extract the data for the limit cycle
x_data = sol[1, :]
y_data = sol[2, :]

poly_points = []
for i in eachindex(x_data)
    push!(poly_points, (x_data[i], y_data[i]))
end


#################
## Generate Data
#################
ops = VanDerPol_cubic(μ)  # Get the operators

# Define the data settings
datasetting = DataSetting(
    N=2,                    # dimension
    num_ic=10,             # number of initial conditions (originally was 10)
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,                # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="C",         # model type
    keep_unstable=false,
    filter_tol=3,
    approx_derivative=false,
)

# Import or generate data depending on the constants
datasetting.ICs, datasetting.num_ic = radial_ic(2.5, datasetting.num_ic)  # originally was 1.5
# foo, bar = generate_data(datasetting, ops)  # Generate the data
# datasetting.ICs = nothing
X, Xdot = generate_data(datasetting, ops)  # Generate the data
# X = hcat(foo, X)
# Xdot = hcat(bar, Xdot)
@info "Total number of data points: $(size(X,2))"


####################
## LyapInf settings
####################
lyapinf_options = LFI.LyapInfOptions(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    is_quad=false,
    is_cubic=true,
    polynomial_order=2
)


###########################
## Infer Lyapunov function
###########################
# Quadratic
P2, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=2.0I(2))

# ## Cubic
# lyapinf_options.polynomial_order = 3
# P3, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=0.45I(2))

## Quartic
# lyapinf_options.polynomial_order = 4
# P4, Q, _, _ = LFI.lyapinf(X, Xdot, lyapinf_options; Qi=0.5I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, A3=ops.A3, dims=(1,3))


##############################
## Optimize the level surface
##############################
# P = 2
V = (x) -> x' * P2 * x
Vdot = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.A3u * ⊘(x,x,x)

cstar, call, x_sample = LFI.sample_maxlevelsurface(
    V, Vdot, 1e5, 2, (-3.0,3.0); method="memory", history=true
)

# # p = 3
# V = (x) -> x' * P3[1] * x + x' * P3[2] * vec(x ⊗ x)
# Vdot = (x) -> (vec(P3[1])' * ⊛(1.0I(2),x) + vec(P3[2])' * ⊛(1.0I(2),x,x)) * (ops.A * x + ops.A3u * ⊘(x,3))
# cstar, call, x_sample = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-3.0,3.0); method="memory", history=true
# )

## p = 4
# V = (x) -> x' * P4[1] * x + x' * P4[2] * vec(x ⊗ x) + x' * P4[3] * vec(x ⊗ x ⊗ x)
# Vdot = (x) -> (vec(P4[1])' * ⊛(1.0I(2),x) + vec(P4[2])' * ⊛(1.0I(2),x,x) + vec(P4[3])' * ⊛(1.0I(2),x,x,x)) * (ops.A * x + ops.A3u * ⊘(x,3))
# cstar, call, x_sample = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-3.0,3.0); method="memory", history=true
# )


# cstar, call, x_sample = LFI.sample_maxlevelsurface(
#     V, Vdot, 1e5, 2, (-3.0,3.0); method="memory", history=true
# )

# # Use data to make completely black-box
# Vdot_ = (x,xdot) -> xdot' * P * x + x' * P * xdot
# cstar = LFI.sample_maxlevelsurface(
#     V, Vdot_, 1e5, 2, (-4,4); method="memory", history=true,
#     with_data=true, X=X, Xdot=Xdot
# )

## Print the results
ρstar = sqrt(cstar) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar)


########################################################
## Plot the level surface convergence and estimated DoA
########################################################
fig1 = plot_cstar_convergence(call)
display(fig1)

fig2 = plot_doa_results2(
    ops, cstar, x_sample, V, Vdot, (-3.5,3.5), (-3.5,3.5);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="Van der Pol", dims="C",
    with_samples=false, with_training_data=false, training_data=X,
    analytical_doa=hcat(x_data, y_data), 
    poly_points=poly_points,
    with_Vdot_area=false, with_streamplot=true, 
    with_colorbar=false, with_ball=false
)
display(fig2)


####################
## Save the figures
####################
# save("scripts/ODE/plot/van_der_pol/cstar_convergence.png", fig1)
save("scripts/ODE/plot/van_der_pol/estimated_doa_results_p3.png", fig2)