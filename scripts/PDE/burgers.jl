"""
LyapInf examples for the Burgers' equation
"""

#############
## Packages
#############
using CairoMakie
using Distributions: Uniform
using Kronecker
using LinearAlgebra
using Random: randn
import Parameters: @with_kw
import HSL_jll

###############
## My modules
###############
using LiftAndLearn
using LyapunovFunctionInference
const LnL = LiftAndLearn
const LFI = LyapunovFunctionInference

################
## My functions
################
include("utilities/grf.jl")
include("utilities/plot_theme.jl")


###############
## Setup 
###############
# First order Burger's equation setup
Ω = (0.0, 1.0)
Nx = 2^7; dt = 1e-4
burgers = LnL.BurgersModel(
    spatial_domain=Ω, time_domain=(0.0, 1.0), Δx=(Ω[2] + 1/Nx)/Nx, Δt=dt,
    diffusion_coeffs=0.05, BC=:periodic, conservation_type=:EP
)

# Reduced dimensions and OpInf options
rmin = 1  # min dimension
rmax = 15  # max dimension

options = LnL.LSOpInfOption(
    system=LnL.SystemStructure(
        is_lin=true,
        is_quad=true,
        has_control=true,
        has_output=true,
    ),
    vars=LnL.VariableStructure(
        N=1,
    ),
    data=LnL.DataStructure(
        Δt=dt,
        deriv_type="SI",
        DS=100,
    ),
    optim=LnL.OptimizationSetting(
        verbose=true,
    ),
)

# Downsampling rate
DS = options.data.DS
Tdim_ds = size(1:DS:burgers.time_dim, 1)  # downsampled time dimension


###########################################################
## Generate initial condition from a Gaussian random field
###########################################################
τ = 5
α = 1
klgrf = KLGRF(τ=τ, α=α, BC="P")

## Plot initial conditions
with_theme(ace_light) do
    fig = Figure(fontsize=20, size=(700,400))
    ax = Axis(fig[1,1], xlabel="x", ylabel="u(x,0)", title=L"GRF: $\tau=%$τ, ~\alpha=%$α$")
    lines = []
    labels = []
    for n in [1, 5, 10, 20, 50, 100]
        ui = klgrf(burgers.xspan, n, burgers.spatial_domain[2])
        ln = lines!(ax, burgers.xspan, ui)
        push!(lines, ln)
        push!(labels, "N = $n")
    end
    Legend(fig[1,2], lines, labels)
    display(fig)
end


################################
## Generate the training data
################################
A, F = burgers.finite_diff_model(burgers, burgers.diffusion_coeffs)
op_fom = LnL.Operators(A=A, F=F)
num_IC = 10
Xall = Vector{Matrix{Float64}}(undef, num_IC)
Xdotall = Vector{Matrix{Float64}}(undef, num_IC)
X_sample = nothing
for i in 1:num_IC
    ui = klgrf(burgers.xspan, 3, burgers.spatial_domain[2], 1)
    states = burgers.integrate_model(A, F, burgers.tspan, ui)
    X_sample = states  # Save the last sample for later use
    tmp = states[:, 2:end]
    Xall[i] = tmp[:, 1:DS:end]  # downsample data
    tmp = (states[:, 2:end] - states[:, 1:end-1]) / burgers.Δt
    Xdotall[i] = tmp[:, 1:DS:end]  # downsample data
    @info "Loop #$i of generating training data"
end
X = reduce(hcat, Xall)
R = reduce(hcat, Xdotall)

# Compute the POD basis from the training data
Vrmax = svd(X).U[:, 1:rmax]


## Plot the Burgers' equation for verification
with_theme(ace_light) do
    fig = Figure(fontsize=20, size=(1300,500))
    ax1 = Axis3(fig[1, 1], xlabel="x", ylabel="t", zlabel="u(x,t)")
    surface!(ax1, burgers.xspan, burgers.tspan, X_sample)
    ax2 = Axis(fig[1, 2], xlabel="x", ylabel="t")
    hm = heatmap!(ax2, burgers.xspan, burgers.tspan, X_sample)
    Colorbar(fig[1, 3], hm)
    display(fig)
end

#####################################
## Compute the intrusive POD model
#####################################
op_int = LnL.pod(op_fom, Vrmax, options)

#####################################
## Compute the OpInf model
#####################################
# op_inf = LnL.inferOp(X, zeros(Tdim_ds,1), zeros(Tdim_ds,1), Vrmax, Vrmax' * R, opinf_options)


#####################################
## Generate new data for LyapInf
#####################################
# Xall = Vector{Matrix{Float64}}(undef, LyapInf_IC[:n])
# Xdotall = Vector{Matrix{Float64}}(undef, LyapInf_IC[:n])
# ct = 1
# for a in LyapInf_IC[:a], b in LyapInf_IC[:b], c in LyapInf_IC[:c]
#     states = burgers.semiImplicitEuler(op_int.A, op_int.F, burgers.t, Vrmax' * LyapInf_IC[:f](a, b, c))
#     tmp = states[:, 2:end]
#     Xall[ct] = tmp[:, 1:DS:end]  # downsample data
#     tmp = (states[:, 2:end] - states[:, 1:end-1]) / burgers.Δt
#     Xdotall[ct] = tmp[:, 1:DS:end]  # downsample data
#     @info "(Loop #$ct) Generated training data for a = $a, b = $b, c = $c"
#     ct += 1
# end
# X_lf = reduce(hcat, Xall)
# R_lf = reduce(hcat, Xdotall)


#####################################
## Intrusive LyapInf for POD model
#####################################
ds2= 1  # another downsampling for lyapinf
lyapinf_options = LFI.LyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    # opt_max_iter=10,
    # δJ=1e-3,
    # α=1e-8,
    # β=1e-8
)
P1, Q1, cost1, ∇cost1 = LFI.lyapinf(op_int, Vrmax' * X[:,1:ds2:end], lyapinf_options; Qi=0.001I(rmax))

## 
foo = -(op_int.A' * P1' + P1 * op_int.A)
eigvals(foo)


###############################
## Compute the stability radii
###############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P1)
ρskp, _ = LFI.skp_levelsurface(P1, op_int.A, H=op_int.H, dims=(1,2))  # SKP level surface


#####################################
## Compute optimal max level surface
#####################################
cstar1 = LFI.opt_maxlevelsurface(op_int, P1, (1,2); verbose=true)

# Print the results
ρstar1 = sqrt(cstar1) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar1)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from LyapInf: ", ρmin)
println("Optimal max stability radius from LyapInf: ", ρstar1)


#####################################
## Intrusive LyapInf for OpInf model
#####################################
# P_inf, Q_inf, cost, ∇cost = LFI.Int_LyapInf(op_inf, Vrmax' * X[:,1:ds2:end], int_lyapinf_options)


#####################################
## Non-intrusive LyapInf
#####################################
nilyapinf_options = LFI.NILyapInf_options(
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="ma86",
    verbose=true,
    optimize_PandQ="P",
    HSL_lib_path=HSL_jll.libhsl_path,
    # opt_max_iter=500,
    # δJ=1e-5,
    # α=1e-6,
)
P2, Q2, cost2, ∇cost2 = LFI.nilyapinf(Vrmax' * X[:,1:ds2:end], Vrmax' * R[:,1:ds2:end], nilyapinf_options; Qi=0.001I(rmax))


## 
foo = -(op_int.A' * P2 + P2 * op_int.A)
eigen(foo).values

###############################
## Compute the stability radii
###############################
ρmin, ρmax = LFI.minmax_ellipsoid_radius(P2)
ρskp, _ = LFI.skp_levelsurface(1.0I(rmax), op_int.A, H=op_int.H, dims=(1,2))  # SKP level surface


#####################################
## Compute optimal max level surface
#####################################
cstar2 = LFI.opt_maxlevelsurface(op_int, P2, (1,2); verbose=true)

# Print the results
ρstar2 = sqrt(cstar2) * ρmin  # optimized level surface
println("Optimal max level surface: ", cstar2)
println("SKP stability radius: ", ρskp)
println("Non-optimized stability radius from LyapInf: ", ρmin)
println("Optimal max stability radius from LyapInf: ", ρstar2)




##############################################
## Plot the DoA for all reduced dimensions
##############################################
function interpolate_extrapolate_column(v)
    # Find valid (non-NaN and non-zero) indices and corresponding values
    valid_indices = findall(x -> !isnan(x) && x != 0, v)
    valid_values = v[valid_indices]

    if isempty(valid_indices)
        return v  # Return original if no valid points
    end

    # Extrapolate at the beginning if needed
    if isnan(v[1]) || iszero(v[1])
        if length(valid_indices) > 1
            slope = (valid_values[2] - valid_values[1]) / (valid_indices[2] - valid_indices[1])
            v[1] = valid_values[1] - slope * (valid_indices[1] - 1)
        else
            v[1] = valid_values[1]  # Use the single valid value if only one exists
        end
    end

    # Interpolate missing values
    for i in 2:length(v) - 1
        if isnan(v[i]) || v[i] == 0
            lower_index = findlast(j -> j < i, valid_indices)
            upper_index = findfirst(j -> j > i, valid_indices)
            if isnothing(lower_index) || isnothing(upper_index)
                continue  # Skip if there's no surrounding valid values
            end
            # Linear interpolation
            v[i] = ((valid_values[lower_index] * (valid_indices[upper_index] - i) +
                     valid_values[upper_index] * (i - valid_indices[lower_index])) /
                    (valid_indices[upper_index] - valid_indices[lower_index]))
        end
    end

    # Extrapolate at the end if needed
    if isnan(v[end]) || iszero(v[end])
        if length(valid_indices) > 1
            slope = (valid_values[end] - valid_values[end - 1]) / (valid_indices[end] - valid_indices[end - 1])
            v[end] = valid_values[end] + slope * (length(v) - valid_indices[end])
        else
            v[end] = valid_values[end]  # Use the single valid value if only one exists
        end
    end

    return v
end
##
ρ_all = zeros(rmax,3)
ρskp_all = zeros(rmax,2)
fig2 = Figure(size=(900,600), fontsize=20)
ax = Axis(fig2[1,1],
    ylabel=L"DoA $$",
    xlabel=L"reduced dimension, $r$",
    xticks=rmin:rmax,
    yscale=log10,
)
for (i,r) in enumerate(rmin:rmax)
    # Intrusive POD
    P = P_int[1:r, 1:r]
    A = op_int.A[1:r, 1:r]
    H = LnL.extractH(op_int.H, r)
    F = LnL.extractF(op_int.F, r)
    V = (x) -> x' * P * x
    Vdot = (x) -> x' * P * A * x + x' * P * F * (x ⊘ x)
    c_star = LFI.doa_sampling(
        V,
        Vdot,
        1e6, r, (-100,100);
        method="memory", history=false, uniform_state_space=true
    )
    ρ_all[i,1] = sqrt(c_star/maximum(eigvals(P)))
    ρskp_all[i,1] = LFI.skp_stability_rad(A, H, Q_int[1:r,1:r])

    # OpInf
    P = P_inf[1:r, 1:r]
    A = op_inf.A[1:r, 1:r]
    H = LnL.extractH(op_inf.H, r)
    F = LnL.extractF(op_inf.F, r)
    V = (x) -> x' * P * x
    Vdot = (x) -> x' * P * A * x + x' * P * F * (x ⊘ x)
    c_star = LFI.doa_sampling(
        V,
        Vdot,
        1e6, r, (-100,100);
        method="memory", history=false, uniform_state_space=true
    )
    ρ_all[i,2] = sqrt(c_star/maximum(eigvals(P)))
    ρskp_all[i,2] = LFI.skp_stability_rad(A, H, Q_inf[1:r,1:r])

    # Non-intrusive
    P = P_star[1:r, 1:r]
    A = op_int.A[1:r, 1:r]
    H = LnL.extractH(op_int.H, r)
    F = LnL.extractF(op_int.F, r)
    V = (x) -> x' * P * x
    Vdot = (x) -> x' * P * A * x + x' * P * F * (x ⊘ x)
    c_star = LFI.doa_sampling(
        V,
        Vdot,
        1e6, r, (-100,100);
        method="memory", history=false, uniform_state_space=true
    )
    ρ_all[i,3] = sqrt(c_star/maximum(eigvals(P)))
end
ρ_all_save = copy(ρ_all)
ρ_all = mapslices(interpolate_extrapolate_column, ρ_all; dims=1)
scatterlines!(ax, rmin:rmax, ρ_all[:,1], label="POD")
scatterlines!(ax, rmin:rmax, ρ_all[:,2], label="OpInf")
scatterlines!(ax, rmin:rmax, ρ_all[:,3], label="Non-intrusive")
scatterlines!(ax, rmin:rmax, ρskp_all[:,1], label="POD (SKP)", linestyle=:dash)
scatterlines!(ax, rmin:rmax, ρskp_all[:,2], label="OpInf (SKP)", linestyle=:dash)
fig2[1,2] = Legend(fig2, ax)
display(fig2)



##################
## Verify DoA
##################
## Function
function verify_DoA(
    op, ic_param_bnd, ic_func; 
    Vr=nothing, max_iter=500, full=true, xticks=false, xlim=false, legend_loc=:top
)
    fig = Figure(size=(900,600), fontsize=20)
    if full
        ax = Axis(fig[1,1],
            ylabel=L"\log\left(\frac{\max\Vert\mathbf{x}(t)\Vert_2}{\Vert\mathbf{x}_0\Vert_2}\right)",
            xlabel=L"\Vert\mathbf{x}_0\Vert_2",
        )
    else
        ax = Axis(fig[1,1],
            ylabel=L"\log\left(\frac{\max\Vert\hat{\mathbf{x}}(t)\Vert_2}{\Vert\hat{\mathbf{x}}_0\Vert_2}\right)",
            xlabel=L"\Vert\hat{\mathbf{x}}_0\Vert_2",
        )
    end        

    A, F = op.A, op.F
    N = length(ic_param_bnd)
    ρ_true = Inf
    for _ in 1:max_iter
        foo = zeros(N)
        for (i, p) in enumerate(ic_param_bnd)
            foo[i] = rand(Uniform(p[1], p[2]), 1, 1)[1]
        end        

        if full
            ic_ = ic_func(foo...)
            ic_norm = norm(ic_)
            states = burgers.semiImplicitEuler(A, F, burgers.t, ic_)
        else
            ic_ = ic_func(foo...)
            ic_ = Vr' * ic_  # Project the initial condition to the reduced space
            ic_norm = norm(ic_)
            states = burgers.semiImplicitEuler(A, F, burgers.t, ic_)
        end

        if any(isnan.(states)) || any(isinf.(states))
            scatter!(ax, ic_norm, 0, color=:black, label="", marker=:x, markersize=15)

            # Update the estimated true DoA
            if ρ_true > ic_norm
                ρ_true = ic_norm
            end
        else
            state_norms = norm.(eachcol(states), 2)
            max_norm = maximum(state_norms)
            
            # Check if the maximum norm throughout the trajectory stays within the domain of attraction
            if max_norm <= ic_norm
                scatter!(ax, ic_norm, log.(max_norm ./ ic_norm), color=:green3, strokewidth=0, label="")
            else
                scatter!(ax, ic_norm, log.(max_norm ./ ic_norm), color=:red, strokewidth=0, label="")

                # Update the estimated true DoA
                if ρ_true > ic_norm
                    ρ_true = ic_norm
                end
            end
        end
    end
    vlines!(ax, ρ_true, color=:blue3, linestyle=:dash, label="")

    # Legend
    elem1 = MarkerElement(color=:green3, markersize=10, marker=:circle, strokewidth=0)
    elem2 = MarkerElement(color=:red, markersize=10, marker=:circle, strokewidth=0)
    elem3 = MarkerElement(color=:black, markersize=15, marker=:x)
    elem4 = LineElement(color=:blue3, linestyle=:dash, linewidth=3)
    Legend(fig[1,2],
        [elem1, elem2, elem3, elem4], 
        [
            L"$\max\Vert\textbf{x}(t)\Vert_2 ~\leq~\Vert\textbf{x}_0\Vert_2$", 
            L"$\max\Vert\textbf{x}(t)\Vert_2 ~>~\Vert\textbf{x}_0\Vert_2$",
            L"Unstable: NaN or Inf detected $$",
            L"True DoA: %$(round(ρ_true,digits=4)) $$",
        ], rowgap = 8
    )
    return ρ_true, fig
end

# Initial Condition: exp.(-a * cos.(π .* x .+ b).^2) .+ c
## full
ρ_true1, fig3 = verify_DoA(
    op_fom, ([0.001, 300], [-100, 100], [-100, 100]), IC[:f];
    max_iter=1e3,
)
display(fig3)

## POD-Intrusive model
ρ_true2, fig4 = verify_DoA(
    op_int, ([0.001, 200], [-80, 80], [-80, 80]), IC[:f];
    max_iter=1e3, full=false, Vr=Vrmax
)
display(fig4)

# Initial Condition: a*exp.(-b * cos.(π .* x .+ c).^2) .- d
## POD-Intrusive model
ic_params = (
    [-20, 20],
    [0, 200],
    [-80, 80],
    [-80, 80]
)
ic_func = (a,b,c,d) -> a*exp.(-b * cos.(π .* burgers.x .+ c).^2) .- d
ρ_true3, fig5 = verify_DoA(
    op_int, ic_params, ic_func;
    max_iter=1e3, full=false, Vr=Vrmax
)
display(fig5)

# Initial Condition: a * exp.(-b * cos.(π .* x).^2 .+ c .* sin.(4*π .* x .+ π/3).^2 .- d .* cos.(3*π .* x).^2)
## POD-Intrusive model
ic_params = (
    [-5, 5],
    [-2, 1],
    [-1, 2],
    [-1, 2],
)
ic_func = (a,b,c,d) -> a * exp.(-b * cos.(π .* burgers.x).^2 .+ c .* sin.(4*π .* burgers.x .+ π/3).^2 .- d .* cos.(3*π .* burgers.x).^2) 
ρ_true4, fig6 = verify_DoA(
    op_int, ic_params, ic_func;
    max_iter=5e3, full=false, Vr=Vrmax
)
display(fig6)


# Initial Condition: A * sin(2 * π * ceil(a) * x .+ b)
## POD-Intrusive model
ic_params = (
    [-200, 200],
    [0.01, 100],
    [-100, 100],
)
ic_func = init_wave = (A,a,b) -> A .* sin.(2 * pi * ceil(a) * burgers.x .+ b) 
ρ_true5, fig7 = verify_DoA(
    op_int, ic_params, ic_func;
    max_iter=5e3, full=false, Vr=Vrmax
)
display(fig7)