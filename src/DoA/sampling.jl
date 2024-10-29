"""
$(SIGNATURES)

Sample the maximum level surface of a function using memoryless algorithm in [NajafiFSM2016](@citet).
"""
function sampling_memoryless(V::Function, Vdot::Function, ns::Real, N::Int, 
        state_space::Union{Array,Tuple}; uniform_state_space::Bool=true, history=false, initial_cstar=Inf)
    c_hat_star = initial_cstar
    xi = zeros(N)
    if history
        chistory = zeros(Int(ns))
        xi_all = zeros(N,Int(ns))
    end
    is_array = typeof(state_space[1]) <: Union{Array,Tuple}
    for j = 1:Int(ns)
        if uniform_state_space && !is_array
            rand!(Uniform(state_space[1], state_space[2]), xi)
        else
            @inbounds for i = 1:N
                xi[i] = rand(Uniform(state_space[i][1], state_space[i][2]))
            end
        end

        Vdot_xi = Vdot(xi)
        V_xi = V(xi)

        if Vdot_xi >= 0 && V_xi < c_hat_star
            c_hat_star = V_xi
        end

        if history
            xi_all[:,j] = xi
            chistory[j] += c_hat_star
        end
    end
    if history
        return c_hat_star, chistory, xi_all
    else
        return c_hat_star
    end
end


"""
$(SIGNATURES)

Sample the maximum level surface of a function using memoryless algorithm in [NajafiFSM2016](@citet)
for lifted systems.
"""
function sampling_memoryless(V::Function, Vdot::Function, ns::Real, N::Int, Nl::Int, gp::Int, 
        state_space::Union{Array,Tuple}, lifter::lifting; uniform_state_space::Bool=true, history=false)
    c_hat_star = Inf

    xi = zeros(N)
    xi_lift = zeros(Nl)
    if history
        chistory = zeros(Int(ns))
        xi_all = zeros(N,Int(ns))
    end
    is_array = typeof(state_space[1]) <: Union{Array,Tuple}
    for j = 1:Int(ns)
        if uniform_state_space && !is_array
            rand!(Uniform(state_space[1], state_space[2]), xi)
            xi_lift = vec(lifter.map(xi, gp))
        else
            @inbounds for i = 1:N
                xi[i] = rand(Uniform(state_space[i][1], state_space[i][2]))
            end
            xi_lift = vec(lifter.map(xi, gp))
        end

        Vdot_xi = Vdot(xi_lift)
        V_xi = V(xi_lift)

        if Vdot_xi >= 0 && V_xi < c_hat_star
            c_hat_star = V_xi
        end

        if history
            xi_all[:,j] = xi
            chistory[j] += c_hat_star
        end
    end
    if history
        return c_hat_star, chistory, xi_all
    else
        return c_hat_star
    end
end


# """
# $(SIGNATURES)

# Sample the maximum level surface of a function using memory algorithm in [NajafiFSM2016](@citet).
# """
# function sampling_with_memory(V::Function, Vdot::Function, ns::Real, N::Int, 
#                               state_space::Union{Array,Tuple}; uniform_state_space::Bool=true, history::Bool=false,
#                               initial_cstars::AbstractArray{<:Real}=[0.0,Inf])
#     c_underbar_star = initial_cstars[1]
#     c_bar_star = initial_cstars[2]
#     E = [0.0]
#     sizehint!(E, Int(ns)+1)
#     xi = zeros(N)
#     if history
#         chistory = zeros(Int(ns))
#         xi_all = zeros(N,Int(ns))
#     end
#     is_array = typeof(state_space[1]) <: Union{Array,Tuple}
#     for j = 1:Int(ns)
#         if uniform_state_space && !is_array
#             rand!(Uniform(state_space[1], state_space[2]), xi)
#         else
#             @inbounds for i = 1:N
#                 xi[i] = rand(Uniform(state_space[i][1], state_space[i][2]))
#             end
#         end

#         Vdot_xi = Vdot(xi)
#         V_xi = V(xi)

#         if Vdot_xi < 0 && V_xi < c_bar_star
#             push!(E, V_xi)
#             if V_xi > c_underbar_star
#                 c_underbar_star = V_xi
#             end
#         elseif Vdot_xi >= 0 && V_xi < c_bar_star
#             c_bar_star = V_xi
#             if c_underbar_star >= c_bar_star
#                 c_underbar_star = maximum(filter(c -> c < c_bar_star, E); init=c_underbar_star)
#             end
#         end

#         if history
#             xi_all[:,j] = xi
#             chistory[j] += c_underbar_star
#         end
#     end
#     if history
#         return c_underbar_star, c_bar_star, chistory, xi_all
#     else
#         return c_underbar_star, c_bar_star
#     end
# end

function sampling_with_memory(V::Function, Vdot::Function, ns::Real, N::Int, 
        state_space::Union{Array,Tuple}; uniform_state_space::Bool=true, history::Bool=false)
    c_underbar_star = 0
    c_bar_star = Inf
    E = [0.0]
    sizehint!(E, Int(ns)+1)
    xi = zeros(N)
    if history
        chistory = zeros(Int(ns))
        xi_all = zeros(N,Int(ns))
    end
    is_array = typeof(state_space) <: Array
    for j = 1:Int(ns)
        if uniform_state_space && !is_array
            rand!(Uniform(state_space[1], state_space[2]), xi)
        else
            @inbounds for i = 1:N
                xi[i] = rand(Uniform(state_space[i][1], state_space[i][2]))
            end
        end

        Vdot_xi = Vdot(xi)
        V_xi = V(xi)

        if Vdot_xi < 0 && V_xi < c_bar_star
            push!(E, V_xi)
            if V_xi > c_underbar_star
                c_underbar_star = V_xi
            end
        elseif Vdot_xi >= 0 && V_xi < c_bar_star
            c_bar_star = V_xi
            if c_underbar_star >= c_bar_star
                tmp = filter(c -> c < c_bar_star, E)
                if !isempty(tmp)
                    c_underbar_star = maximum(tmp)
                end
                # c_underbar_star = maximum(filter(c -> c < c_bar_star, E))
            end
        end

        if history
            xi_all[:,j] = xi
            chistory[j] += c_underbar_star
        end
    end
    if history
        return c_underbar_star, chistory, xi_all
    else
        return c_underbar_star
    end
end

function sampling_with_memory(V::Function, Vdot::Function, X::AbstractArray, Xdot::AbstractArray)
    c_underbar_star = 0
    c_bar_star = Inf
    E = [0.0]
    sizehint!(E, size(X, 2)+1)

    # Shuffle the data
    shuffled_idx = shuffle(1:size(X, 2))
    X = X[:,shuffled_idx]
    Xdot = Xdot[:,shuffled_idx]

    for (x, xdot) in zip(eachcol(X), eachcol(Xdot))
        Vdot_xi = Vdot(x, xdot)
        V_xi = V(x)

        if Vdot_xi < 0 && V_xi < c_bar_star
            push!(E, V_xi)
            if V_xi > c_underbar_star
                c_underbar_star = V_xi
            end
        elseif Vdot_xi >= 0 && V_xi < c_bar_star
            c_bar_star = V_xi
            if c_underbar_star >= c_bar_star
                c_underbar_star = maximum(filter(c -> c < c_bar_star, E))
            end
        end
    end
    return c_underbar_star
end


"""
$(SIGNATURES)

Sample the maximum level surface of a function using memory algorithm in [NajafiFSM2016](@citet)
for lifted systems.
"""
function sampling_with_memory(V::Function, Vdot::Function, ns::Real, N::Int, Nl::Int, gp::Int,
        state_space::Union{Array,Tuple}, lifter::lifting; uniform_state_space::Bool=true, history=false)
    c_underbar_star = 0
    c_bar_star = Inf
    E = [0.0]
    sizehint!(E, Int(ns)+1)
    xi = zeros(N)
    xi_lift = zeros(Nl)
    if history
        chistory = zeros(Int(ns))
        xi_all = zeros(N,Int(ns))
    end
    is_array = typeof(state_space[1]) <: Union{Array,Tuple}
    for j = 1:Int(ns)
        if uniform_state_space && !is_array
            rand!(Uniform(state_space[1], state_space[2]), xi)
            xi_lift = vec(lifter.map(xi, gp))
        else
            @inbounds for i = 1:N
                xi[i] = rand(Uniform(state_space[i][1], state_space[i][2]))
            end
            xi_lift = vec(lifter.map(xi, gp))
        end

        Vdot_xi = Vdot(xi_lift)
        V_xi = V(xi_lift)

        if Vdot_xi < 0 && V_xi < c_bar_star
            push!(E, V_xi)
            if V_xi > c_underbar_star
                c_underbar_star = V_xi
            end
        elseif Vdot_xi >= 0 && V_xi < c_bar_star
            c_bar_star = V_xi
            if c_underbar_star >= c_bar_star
                c_underbar_star = maximum(filter(c -> c < c_bar_star, E))
            end
        end

        if history
            xi_all[:,j] = xi
            chistory[j] += c_underbar_star
        end
    end

    if history
        return c_underbar_star, chistory, xi_all
    else
        return c_underbar_star
    end
end




"""
$(SIGNATURES)

Sample the maximum level surface of a function using original enhanced algorithm based on [NajafiFSM2016](@citet).

# Enhancements
- Stratified Sampling: Divide the state space into strata and sample more systematically from each stratum.
- Quasi-Monte Carlo Methods: These methods use low-discrepancy sequences instead of random sampling to
  ensure a more uniform coverage of the space, which can lead to faster convergence in higher dimensions.
"""
function enhanced_sampling_with_memory(V::Function, V_dot::Function, ns::Real, N::Int, 
        state_space::Array, n_strata::Int; history=false, sampler="sobol", initial_cstars=[0.0,Inf])
    
    @assert (sampler in ["sobol", "faure", "halton", "golden"]) "Invalid sampler."
    sampler_dict = Dict(
        "sobol" => QuasiMonteCarlo.SobolSample(),
        "faure" => QuasiMonteCarlo.FaureSample(),
        "halton" => QuasiMonteCarlo.HaltonSample(),
        "golden" => QuasiMonteCarlo.GoldenSample()
    )

    function stratify_state_space(state_space, n_strata)
        num_dims = length(state_space)
        n_strata_per_dim = round(Int, n_strata ^ (1 / num_dims))

        # Initialize ranges for each dimension
        ranges = [range(state_space[dim][1], stop=state_space[dim][2], length=n_strata_per_dim+1) for dim in 1:num_dims]

        # Preallocate lower and upper bounds
        lb = Array{Float64,2}(undef, n_strata_per_dim ^ num_dims, num_dims)
        ub = Array{Float64,2}(undef, n_strata_per_dim ^ num_dims, num_dims)

        # Non-recursive function to generate strata
        indices = ones(Int, num_dims)
        for i in 1:size(lb, 1)
            for dim in 1:num_dims
                lb[i, dim], ub[i, dim] = ranges[dim][indices[dim]], ranges[dim][indices[dim] + 1]
            end

            # Update indices
            dim = 1
            while dim <= num_dims
                indices[dim] += 1
                if indices[dim] <= n_strata_per_dim
                    break
                else
                    indices[dim] = 1
                    dim += 1
                end
            end
        end

        return lb, ub
    end

    c_underbar_star = initial_cstars[1]
    c_bar_star = initial_cstars[2]
    E = [0.0]
    sizehint!(E, Int(ns)+1)

    if history
        chistory = zeros(Int(ns))
        xi_all = zeros(N,Int(ns))
    end

    # Stratify the state space into n_strata
    strata_lb, strata_ub = stratify_state_space(state_space, n_strata)
    n_strata = size(strata_lb, 1)

    xi = Vector{Float64}(undef, N)
    sample_per_stratum = div(Int(ns), n_strata)
    ct = 1

    # Shuffle the strata (experimental)
    strata_indices = shuffle(1:n_strata)
    for k in 1:n_strata
        # lb = strata_lb[k,:]
        # ub = strata_ub[k,:]

        lb = strata_lb[strata_indices[k],:]
        ub = strata_ub[strata_indices[k],:]
        # sobol = Sobol.SobolSeq(lb, ub)
        samples = QuasiMonteCarlo.sample(sample_per_stratum, lb, ub, sampler_dict[sampler])
        for i = 1:sample_per_stratum
            # Quasi-Monte Carlo sampling within the current stratum
            # Sobol.next!(sobol, xi)
            xi = samples[:,i]
            
            if V_dot(xi) < 0 && V(xi) < c_bar_star
                push!(E, V(xi))
                if V(xi) > c_underbar_star
                    c_underbar_star = V(xi)
                end
            elseif V_dot(xi) >= 0 && V(xi) < c_bar_star
                c_bar_star = V(xi)
                if c_underbar_star >= c_bar_star
                    c_underbar_star = try
                        maximum(filter(c -> c < c_bar_star, E))
                    catch e 
                        if isa(e, MethodError) 
                            continue
                        else
                            @error e 
                        end
                    end
                end
            end

            if history
                xi_all[:,ct] = xi
                chistory[ct] += c_underbar_star
            end

            ct += 1  # increment counter
        end
    end

    if history
        return c_underbar_star, chistory, xi_all
    else
        return c_underbar_star
    end
end


"""
$(SIGNATURES)

Sample the maximum level surface of a function using original enhanced algorithm based on [NajafiFSM2016](@citet)
for lifted systems.

# Enhancements
- Stratified Sampling: Divide the state space into strata and sample more systematically from each stratum.
- Quasi-Monte Carlo Methods: These methods use low-discrepancy sequences instead of random sampling to
  ensure a more uniform coverage of the space, which can lead to faster convergence in higher dimensions.
"""
function enhanced_sampling_with_memory(V::Function, V_dot::Function, ns::Real, N::Int, Nl::Int,
        gp::Int, state_space::Union{Array,Tuple}, n_strata::Int, lifter::lifting; history=false, sampler="sobol")

    @assert (sampler in ["sobol", "faure", "halton", "golden"]) "Invalid sampler."
    sampler_dict = Dict(
        "sobol" => QuasiMonteCarlo.SobolSample(),
        "faure" => QuasiMonteCarlo.FaureSample(),
        "halton" => QuasiMonteCarlo.HaltonSample(),
        "golden" => QuasiMonteCarlo.GoldenSample(),
    )

    function stratify_state_space(state_space, n_strata)
        num_dims = length(state_space)
        n_strata_per_dim = round(Int, n_strata ^ (1 / num_dims))

        # Initialize ranges for each dimension
        ranges = [range(state_space[dim][1], stop=state_space[dim][2], length=n_strata_per_dim+1) for dim in 1:num_dims]

        # Preallocate lower and upper bounds
        lb = Array{Float64,2}(undef, n_strata_per_dim ^ num_dims, num_dims)
        ub = Array{Float64,2}(undef, n_strata_per_dim ^ num_dims, num_dims)

        # Non-recursive function to generate strata
        indices = ones(Int, num_dims)
        for i in 1:size(lb, 1)
            for dim in 1:num_dims
                lb[i, dim], ub[i, dim] = ranges[dim][indices[dim]], ranges[dim][indices[dim] + 1]
            end

            # Update indices
            dim = 1
            while dim <= num_dims
                indices[dim] += 1
                if indices[dim] <= n_strata_per_dim
                    break
                else
                    indices[dim] = 1
                    dim += 1
                end
            end
        end

        return lb, ub
    end

    c_underbar_star = 0
    c_bar_star = Inf
    E = [0.0]
    sizehint!(E, Int(ns)+1)

    if history
        chistory = zeros(Int(ns))
        xi_all = zeros(N,Int(ns))
    end

    # Stratify the state space into n_strata
    strata_lb, strata_ub = stratify_state_space(state_space, n_strata)
    n_strata = size(strata_lb, 1)

    xi = Vector{Float64}(undef, N)
    xi_lift = Vector{Float64}(undef, Nl)
    sample_per_stratum = div(Int(ns), n_strata)
    ct = 1
    for k in 1:n_strata
        lb = strata_lb[k,:]
        ub = strata_ub[k,:]

        # sobol = Sobol.SobolSeq(lb, ub)
        samples = QuasiMonteCarlo.sample(sample_per_stratum, lb, ub, sampler_dict[sampler])
        for i = 1:sample_per_stratum
            # Quasi-Monte Carlo sampling within the current stratum
            # Sobol.next!(sobol, xi)
            xi = samples[:,i]
            xi_lift = vec(lifter.map(xi, gp))

            if V_dot(xi_lift) < 0 && V(xi_lift) < c_bar_star
                push!(E, V(xi_lift))
                if V(xi_lift) > c_underbar_star
                    c_underbar_star = V(xi_lift)
                end
            elseif V_dot(xi_lift) >= 0 && V(xi_lift) < c_bar_star
                c_bar_star = V(xi_lift)
                if c_underbar_star >= c_bar_star
                    c_underbar_star = try
                        maximum(filter(c -> c < c_bar_star, E))
                    catch e 
                        if isa(e, MethodError) 
                            continue
                        else
                            @error e 
                        end
                    end
                end
            end

            if history
                xi_all[:,ct] = xi
                chistory[ct] += c_underbar_star
            end

            ct += 1  # increment counter
        end
    end

    if history
        return c_underbar_star, chistory, xi_all
    else
        return c_underbar_star
    end
end


"""
$(SIGNATURES)

Sample the maximum level surface of a function using the specified method.

# Arguments
- `V::Function`: Function to be sampled.
- `V_dot::Function`: Derivative of the function to be sampled.
- `ns::Real`: Number of samples.
- `N::Int`: Dimension of the state space.
- `state_space::Union{Array,Tuple}`: State space bounds.
- `Nl::Int=0`: Dimension of the lifted state space.
- `gp::Int=1`: Number of grid points for the lifter.
- `n_strata::Int=2^N`: Number of strata for enhanced sampling.
- `method::String="memoryless"`: Sampling method. Options are memoryless, memory, and enhanced.
- `lifter::lifting=nothing`: Lifting function for lifted systems.
- `uniform_state_space::Bool=true`: Uniform sampling from the state space.
- `history::Bool=false`: Return history of the sampling process.
- `sampler::String="sobol"`: Quasi-Monte Carlo sampler for enhanced sampling.
- `with_data`: use user data
- `X`: user data
- `Xdot`: user time derivative data

# Returns
- `c_hat_star::Real`: Maximum level surface value.
- `chistory::Array{Float64}`: History of the maximum level surface value.
- `xi_all::Array{Float64}`: Sampled points.
"""
function sample_maxlevelsurface(V, V_dot, ns, N, state_space; Nl=0, gp=1,
                                n_strata=Int(2^N), method="memoryless", lifter=nothing, 
                                uniform_state_space=true, history=false, sampler="sobol", 
                                with_data=false, X=nothing, Xdot=nothing, 
                                initial_cstars=method=="memoryless" ? 0.0 : [0.0,Inf])
    if method == "memoryless"
        @assert !with_data "Memoryless method does not support user data."
        if isnothing(lifter)
            return sampling_memoryless(V, V_dot, ns, N, state_space; uniform_state_space=uniform_state_space, history=history, initial_cstar=initial_cstars)
        else
            return sampling_memoryless(V, V_dot, ns, N, Nl, gp, state_space, lifter; uniform_state_space=uniform_state_space, history=history)
        end
    elseif method == "memory"
        if isnothing(lifter)
            if with_data
                @assert !isnothing(X) && !isnothing(Xdot) "User data is required."
                return sampling_with_memory(V, V_dot, X, Xdot)
            else
                # return sampling_with_memory( V, V_dot, ns, N, state_space; uniform_state_space=uniform_state_space, history=history, initial_cstars=initial_cstars)
                return sampling_with_memory( V, V_dot, ns, N, state_space; uniform_state_space=uniform_state_space, history=history)
            end
        else
            return sampling_with_memory(V, V_dot, ns, N, Nl, gp, state_space, lifter; uniform_state_space=uniform_state_space, history=history)
        end
    elseif method == "enhanced"
        @assert !with_data "Enhanced method does not support user data."
        if typeof(state_space) <: Array
            if typeof(state_space[1]) <: Union{Array,Tuple}
            else
                throw(ArgumentError("For the 'enhanced method', the 'state space' must be an array of arrays or tuples."))
            end
        end
        if isnothing(lifter)
            return enhanced_sampling_with_memory(V, V_dot, ns, N, state_space, n_strata; history=history, sampler=sampler, initial_cstars=initial_cstars)
        else
            return enhanced_sampling_with_memory(V, V_dot, ns, N, Nl, gp, state_space, n_strata, lifter; history=history, sampler=sampler)
        end
    else
        error("Invalid method. Options are memoryless, memory, and enhanced.")
    end
end
