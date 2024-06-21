export DoA, skp_stability_rad
export doa_sampling, LEDOA

"""
    DoA(P::AbstractArray{T}) where T

Compute the domain of attraction using inferred Lyapunov function P.

## Arguments
* `P::AbstractArray{T}`: Lyapunov function matrix

## Returns
* `rmin::Float64`: minimum radius of the domain of attraction
* `rmax::Float64`: maximum radius of the domain of attraction
"""
function DoA(P::AbstractArray{T}) where T
    λmin = (abs ∘ eigmin)(P) 
    λmax = (abs ∘ eigmax)(P)
    rmax = 1 / sqrt(λmin)
    rmin = 1 / sqrt(λmax)
    return [rmin, rmax]
end


"""
    skp_stability_rad(Ahat::AbstractArray{T}, Hhat::AbstractArray{T}, P::AbstractArray{T}; 
        div_by_2::Bool=true) where T

Estimate the stability radius of the system using the inferred Lyapunov function P by
Sawant, Kramer, and Peherstorfer (SKP).

## Arguments
* `Ahat::AbstractArray{T}`: inferred system matrix
* `Hhat::AbstractArray{T}`: inferred quadratic term
* `Q::AbstractArray{T}`: quadratic matrix for auxiliary function (not P for the Lyapunov function)
* `div_by_2::Bool=true`: whether to divide the stability radius by 2

## Returns
* `ρhat::Float64`: estimated stability radius

## References
N. Sawant, B. Kramer, and B. Peherstorfer, “Physics-informed regularization and structure preservation
for learning stable reduced models from data with operator inference,” Computer Methods in Applied 
Mechanics and Engineering, vol. 404, p. 115836, Feb. 2023, doi: 10.1016/j.cma.2022.115836.
"""
# function skp_stability_rad(Ahat::AbstractArray{T}, Hhat::AbstractArray{T}, Q::AbstractArray{T}; 
#         div_by_2::Bool=false) where T

#     if div_by_2
#         P = lyapc(Ahat', 0.5*Q)
#     else
#         P = lyapc(Ahat', Q)
#     end
#     L = cholesky(Q).L
#     σmin = minimum(svd(L).S)
#     ρhat = σmin^2 / sqrt(norm(P,2)) / norm(Hhat,2) / 2
#     return ρhat
# end
function skp_stability_rad(P::AbstractArray{T}, Ahat::AbstractArray{T}, Hhat::Union{AbstractArray{T},Nothing}=nothing,
                            Ghat::Union{AbstractArray{T},Nothing}=nothing; dims::Tuple=(1,2)) where T<:Real
    if (2 in dims) && (3 in dims)
        @assert !isnothing(Hhat) && !isnothing(Ghat) "Hhat and Ghat must be provided for quadratic-cubic systems."
        Q = -(Ahat' * P + P * Ahat)
        U = cholesky(Q).U
        σmin = minimum(svd(U).S)

        part1 = sqrt(norm(P,2) * norm(Hhat,2) + 2*σmin^2 * norm(Ghat,2)) / 2 / norm(Ghat,2)
        part2 = sqrt(norm(P,2)) * norm(Hhat,2) / 2 / norm(Ghat,2)
        c_skp = part1 - part2 

    elseif (2 in dims) && !(3 in dims)
        @assert !isnothing(Hhat) "Hhat must be provided for quadratic systems."
        Q = -(Ahat' * P + P * Ahat)
        U = cholesky(Q).U
        σmin = minimum(svd(U).S)
        c_skp = σmin^2 / sqrt(norm(P,2)) / norm(Hhat,2) / 2

    elseif !(2 in dims) && (3 in dims)
        @assert !isnothing(Ghat) "Ghat must be provided for cubic systems."
        Q = -(Ahat' * P + P * Ahat)
        U = cholesky(Q).U
        σmin = minimum(svd(U).S)
        c_skp = σmin / sqrt(2 * norm(Ghat,2))

    else
        error("Invalid dimensions. Support only for quadratic and cubic systems.")
    end
    λmax_P = maximum(eigvals(P))
    ρ_skp = c_skp / sqrt(λmax_P)
    return ρ_skp, c_skp
end



"""
LEDOA: Largest Estimated Domain of Attraction
"""
function LEDOA(V::Function, V_dot::Function, ∇V::Function, ∇Vdot::Function, N::Int; 
        linear_solver::Union{String,Nothing}="ma57", 
        HSL_lib_path::Union{String,Nothing}=nothing, verbose::Bool=true, 
        ci::Real=1e2, xi::Union{AbstractArray,Nothing}=nothing, δ::Real=1.0)

    # ipopt = optimizer_with_attributes(
    #     Ipopt.Optimizer, 
    #     "print_level" => verbose ? 5 : 0, 
    #     "linear_solver" => isnothing(linear_solver) ? "mumps" : linear_solver, 
    #     "hsllib" => HSL_lib_path
    # )
    # model = Model(
    #     optimizer_with_attributes(
    #         Alpine.Optimizer,
    #         "nlp_solver" => ipopt,
    #     ),
    # )

    model = Model(
        optimizer_with_attributes(
            Ipopt.Optimizer, 
            "print_level" => verbose ? 5 : 0, 
            "linear_solver" => isnothing(linear_solver) ? "mumps" : linear_solver, 
            "hsllib" => HSL_lib_path
        ),
    )

    # if !isnothing(linear_solver)
    #     if !isnothing(HSL_lib_path)
    #         set_optimizer_attribute(model, "hsllib", HSL_lib_path)
    #     end
    #     set_optimizer_attribute(model, "linear_solver", linear_solver)
    # end

    # Set up verbose or silent
    # if verbose
    #     unset_silent(model)
    # else
    #     set_silent(model)
    # end 
    # set_optimizer_attribute(model, "print_level", verbose ? 5 : 0)  # Adjusting print level based on verbose flag

    # model = Model(NLopt.Optimizer)
    # set_optimizer_attribute(model, "algorithm", :ISRES)

    # model = Model(Ipopt.Optimizer)
    # Set up verbose or silent

    set_string_names_on_creation(model, false)

    # register(model, :V, 1, V; autodiff=true)
    # register(model, :V_dot, 1, V_dot; autodiff=true)

    @variable(model, c >= eps())
    @variable(model, x[1:N])

    # Set initial values
    # set_start_value(c, ci)
    # if !isnothing(xi)
    #     set_start_value.(x, xi)
    # end


    # @expression(model, vx, V(x))
    # @expression(model, vxdot, V_dot(x))
    
    @info "Setting up the constraints"
    # @constraint(model, V(x) == c)
    # @constraint(model, V_dot(x) .>= 0)

    @operator(model, vx, N, (x...) -> V(collect(x)))
    @operator(model, vxdot, N, (x...) -> V_dot(collect(x)))
    @constraint(model, vx(x...) == c)
    @constraint(model, vxdot(x...) == 0)
    @constraint(model, δ^2 <= sum(x[i]^2 for i = 1:N))

    # ∇V = ϵ∇Vdot
    @info "Setting up the gradient constraints"
    @variable(model, ϵ)
    # ∇V = (x) -> Enzyme.gradient(Enzyme.Reverse, V, x)
    # ∇Vdot = (x) -> Enzyme.gradient(Enzyme.Reverse, V_dot, x)
    @operator(model, ∇V, N, (x...) -> ∇V(collect(x)))
    @operator(model, ∇Vdot, N, (x...) -> ∇Vdot(collect(x)))
    @constraint(model, ∇V(x...) == ϵ * ∇Vdot(x...))

    # @constraint(model, ∇V(x) == ϵ * ∇Vdot(x))

    # @NLconstraint(model, V(x...) == c)
    # @NLconstraint(model, V_dot(x...) >= 0)

    # @constraint(model, [i = 1:N], xtol <= x[i])
    # @objective(model, Min, vx(x...))
    @info "Setting up the objective"
    @objective(model, Min, c)

    @info "Solving the optimization problem"
    JuMP.optimize!(model)

    @info "done"
    # status = termination_status(model)
    # if status == MOI.OPTIMAL
    #     return value(c), value.(x)
    # else
    #     @info """Optimization failed: 
    #     $(status)
    #     """
    #     return nothing, nothing
    # end
    # x_star = value.(x)

    # @assert is_solved_and_feasible(model)

    return value(c), value.(x), value(ϵ)
end

