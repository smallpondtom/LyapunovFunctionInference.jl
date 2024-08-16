"""
Van der Pol oscillator Model
"""

##############
## Packages
##############
using CairoMakie
using DelimitedFiles: writedlm, readdlm
using Kronecker
using LinearAlgebra
import Parameters: @with_kw
import Random: rand, rand!
import DifferentialEquations: solve, ODEProblem, RK4, Tsit5
import HSL_jll


################
## My modules
################
using LiftAndLearn
using LyapunovFunctionInference
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference


################
## My functions
################ 
include("helper_functions/models.jl")
include("helper_functions/integrate_models.jl")  # load this before visualization.jl
include("helper_functions/visualization.jl")


#############
## CONSTANTS
#############
SAMPLE = false
SAVEFIG = true
IMPORTDATA = false  # To reproduce the results in paper, set this to true
SAVEDATA = false    # To reproduce the results in paper, set this to false
FIXED_IC = true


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
    num_ic=10,              # number of initial conditions
    ti=0.0, tf=5.0,        # initial and final time
    dt=0.01,               # time step
    DS=1,                   # down-sampling
    x0_bnds=(-3.0, 3.0),    # initial condition bounds
    model_type="C",         # model type
    keep_unstable=true,
    filter_tol=3,
)

# Import or generate data depending on the constants
if IMPORTDATA
    global X = readdlm("scripts/ODE/data/van_der_pol/X.csv", ',')
    global Xdot = readdlm("scripts/ODE/data/van_der_pol/Xdot.csv", ',')
else
    if FIXED_IC
        θ = range(0, stop=2π*(1-1/datasetting.num_ic), length=datasetting.num_ic)
        datasetting.ICs = [1.5 * [cos(θ[i]), sin(θ[i])] for i in 1:datasetting.num_ic]
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    else
        global X, Xdot = generate_data(datasetting, ops)  # Generate the data
    end
end

## Save the data
if SAVEDATA
    writedlm("scripts/ODE/data/van_der_pol/X.txt", X)
    writedlm("scripts/ODE/data/van_der_pol/Xdot.txt", Xdot)
end


###############################
## Infer the Lyapunov function
###############################
# Compute the Lyapunov Function using the intrusive LyapInf
lyapinf_options = LFI.LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    is_quad=false,
    is_cubic=true,
)
P1, Q, cost, ∇cost = LFI.lyapinf(ops, X, lyapinf_options; Qi=1e-3I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P1)
ρskp, _ = LFI.skp_levelsurface(P1, ops.A, G=ops.G, dims=(1,3))


##############################
## Optimize the level surface
##############################
cstar1, call, x_sample = nothing, nothing, nothing
V1(x) = x' * P1 * x
Vdot1(x) = 2*x' * P1 * ops.A * x + 2*x' * P1 * ops.E * ⊘(x,x,x)
if SAMPLE
    cstar1, call, x_sample = LFI.sample_maxlevelsurface(
        V1, Vdot1, 1e5, 2, (-3.0,3.0); method="memory", history=true
    )
else
    cstar1 = LFI.opt_maxlevelsurface(ops, P1, (1,3); verbose=true)
end

# Print the results
ρstar1 = sqrt(cstar1) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar1)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from LyapInf: ", ρmin)
println("Optimal max stability radius from LyapInf: ", ρstar1)



###############################################################
## Plot level surface convergence and SoA for intrusive method
###############################################################
if SAMPLE
    fig21 = plot_cstar_convergence(call)
    display(fig21)
end
fig22 = plot_doa_results(
    ops, cstar1, x_sample, P1, Vdot1, (-3.5,3.5), (-3.5,3.5);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="E2: LyapInf", dims="C",
    with_samples=false, with_training_data=true, training_data=X,
    analytical_doa=hcat(x_data, y_data), 
    poly_points=poly_points,
    with_Vdot_area=true, with_streamplot=true, with_colorbar=false
)
display(fig22)


#########################
## Non-Intrusive LyapInf
#########################
lyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
)
P2, Q, cost, ∇cost = LFI.nilyapinf(X, Xdot, lyapinf_options; Qi=0.001I(2))


##############################
## Compute the level surfaces
##############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(P2, ops.A, G=ops.G, dims=(1,3))


##############################
## Optimize the level surface
##############################
cstar2, call, x_sample = nothing, nothing, nothing
V2 = (x) -> x' * P2 * x
Vdot2 = (x) -> 2*x' * P2 * ops.A * x + 2*x' * P2 * ops.E * ⊘(x,x,x)
if SAMPLE
    cstar2, call, x_sample = LFI.sample_maxlevelsurface(
        V2, Vdot2, 1e5, 2, (-3.0,3.0); method="memory", history=true
    )
else
    cstar2 = LFI.opt_maxlevelsurface(ops, P2, (1,3); verbose=true)
end

# Print the results
ρstar2 = sqrt(cstar2) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar2)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from NI-LyapInf: ", ρmin)
println("Optimal max stability radius from NI-LyapInf: ", ρstar2)



####################################################################
## Plot level surface convergence and SoAs for non-intrusive method
####################################################################
if SAMPLE
    fig23 = plot_cstar_convergence(call)
    display(fig23)
end
fig24 = plot_doa_results(
    ops, cstar2, x_sample, P2, Vdot2, (-3.5,3.5), (-3.5,3.5);
    heatmap_lb=-1e5, meshsize=1e-2, ax2title="NI-LyapInf", dims="C",
    with_samples=false, with_training_data=true, training_data=X,
    analytical_doa=hcat(x_data, y_data), 
    poly_points=poly_points,
    with_Vdot_area=true, with_streamplot=true, with_colorbar=false 
)
display(fig24)


###############################################
## Plot the comparison of LyapInf & NI-LyapInf
###############################################
fig25 = plot_doa_comparison_results(
    ops.A, ops.E, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-3,3), (-3,3), ρskp; 
    meshsize=1e-2, dims=3
)
display(fig25)


####################################
## Verify the SoA using Monte Carlo
####################################
ρ_mc, fig26 = verify_doa(
    ρstar1, ρstar2, ρskp,
    ([ops.A, ops.E], datasetting.ti, datasetting.tf, datasetting.dt, datasetting.model_type),
    (-3.0,3.0), 5000; M=1.0, dim=datasetting.N
)
display(fig26)


#######################################################
## Plot both LyapInf and NI-LyapInf on the same figure
#######################################################
fig27 = plot_both_doa_results(
    ops, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-3.5,3.5), (-3.5,3.5); 
    heatmap_lb=-100, meshsize=1e-2, dims="C", with_training_data=true, training_data=X
)
display(fig27)


##################################################################
## Plot both LyapInf and NI-LyapInf with unadjusted surface level
##################################################################
fig28 = plot_both_doa_results(
    ops, cstar1, cstar2, P1, P2, Vdot1, Vdot2, (-21,21), (-21,21); 
    heatmap_lb=-500, meshsize=1e-2, dims="C", with_unadjusted_level=true
)
display(fig28)


#########################
## Convergence animation
#########################
indices = vcat(1:100, 101:2:200, 201:5:400, 401:100:10000, 10001:1000:length(c_all))
convergence_animation(ops, c_all, indices, x_sample, P1, Vdot1, (-3,3), (-3,3); 
    heatmap_lb=-0.2, meshsize=1e-2, ax2title="LyapInf", dims="C",
    anim_fname="scripts/ODE/plot/van_der_pol/level_convergence.mp4")


####################
## Save the figures
####################
if SAVEFIG
    save("scripts/ODE/plot/van_der_pol/intrusive.png", fig22)
    save("scripts/ODE/plot/van_der_pol/nonintrusive.png", fig24)
    save("scripts/ODE/plot/van_der_pol/comparison.png", fig25)
    save("scripts/ODE/plot/van_der_pol/verify.pdf", fig26)
    save("scripts/ODE/plot/van_der_pol/intrusive_and_nonintrusive.png", fig27)
    save("scripts/ODE/plot/van_der_pol/RoA_unadjusted.png", fig28)
end