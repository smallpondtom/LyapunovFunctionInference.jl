export LyapInf_options, lyapinf


""" 
    Options for Intrusive Lyapunov Function Inference (LyapInf)

# Fields
- `α::Real = 1e-4`: Eigenvalue shift parameter for P
- `β::Real = 1e-4`: Eigenvalue shift parameter for Q
- `δS::Real = 1e-5`: Symmetricity tolerance for P
- `δJ::Real = 1e-3`: Gradient of objective value tolerance for the optimization
- `max_iter::Int = 100000`: Maximum number of iterations for the optimization
- `opt_max_iter::Int = 100`: Maximum number of iterations for the solving for both P and Q in loop
- `extra_iter::Int = 3`: Number of extra iterations to run after the optimization has converged
- `optimizer::String = "SCS"`: Optimizer to use for the optimization
- `ipopt_linear_solver::String = "none"`: Linear solver for Ipopt
- `verbose::Bool = false`: Enable verbose output for the optimization
- `optimize_PandQ::String = "P"`: Optimize both P and Q
- `HSL_lib_path::String = "none"`: Path to the HSL library
- `is_quad::Bool = true`: If the system is quadratic
- `is_cubic::Bool = false`: If the system is cubic

# Notes
- The system must be either quadratic, cubic, or both.
- Optimize P and Q options are: P, both, and together.
- Optimizer options are: Ipopt and SCS.
- SCS does not support optimizing P and Q together.

# Example
```julia
options = LyapInf_options(
    α=1e-4,
    β=1e-4,
    δS=1e-5,
    δ∇J=1e-3,
    max_iter=100000,
    opt_max_iter=100,
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="none",
    verbose=false,
    optimize_PandQ="P",
    HSL_lib_path="none",
    is_quad=true,
    is_cubic=false
)
```
"""
@with_kw mutable struct LyapInf_options 
    α::Real                     = 1e-4     # Eigenvalue shift parameter for P
    β::Real                     = 1e-4     # Eigenvalue shift parameter for Q
    δS::Real                    = 1e-5     # Symmetricity tolerance for P
    δJ::Real                    = 1e-3     # gradient of Objective value tolerance for the optimization
    max_iter::Int               = 100000   # Maximum number of iterations for the optimization
    opt_max_iter::Int           = 100      # Maximum number of iterations for the solving for both P and Q in loop
    extra_iter::Int             = 3        # Number of extra iterations to run after the optimization has converged
    optimizer::String           = "SCS"    # Optimizer to use for the optimization
    ipopt_linear_solver::String = "none"   # Linear solver for Ipopt
    verbose::Bool               = false    # Enable verbose output for the optimization
    optimize_PandQ::String      = "P"      # Optimize both P and Q 
    HSL_lib_path::String        = "none"   # Path to the HSL library
    is_quad::Bool               = true     # If the system is quadratic
    is_cubic::Bool              = false    # If the system is cubic

    @assert (is_quad || is_cubic) "The system must be either quadratic, cubic, or both."
    @assert (optimize_PandQ in ["P", "joint", "alternate"]) "Optimize P and Q options are: P, joint, and alternate."
    @assert (optimizer in ["ipopt", "Ipopt", "SCS"]) "Optimizer options are: Ipopt and SCS."
    @assert !(optimizer == "SCS" && optimize_PandQ == "joint") "SCS does not support optimizing P and Q together."
end


function optimize_P(op::Operators, X::AbstractArray{T}, Q::AbstractArray{T}, 
        options::LyapInf_options; Pi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    X2 = unique_kron_snapshot_matrix(X, 2)
    X3 = options.is_quad ? unique_kron_snapshot_matrix(X, 3) : 0.0
    X4 = unique_kron_snapshot_matrix(X, 4)

    # Unpack operators
    A = op.A 
    H = op.A2
    G = op.A3

    if options.optimizer in ["ipopt", "Ipopt"]  # Ipopt prefers constraints
        model = Model(Ipopt.Optimizer)
        set_optimizer_attribute(model, "max_iter", options.max_iter)
        if options.ipopt_linear_solver != "none"
            if options.HSL_lib_path != "none"
                set_attribute(model, "hsllib", options.HSL_lib_path)
            end
            set_attribute(model, "linear_solver", options.ipopt_linear_solver)
        end
        # Set up verbose or silent
        if !options.verbose
            set_silent(model)
        end 
        set_string_names_on_creation(model, false)

        @variable(model, P[1:n, 1:n], Symmetric)
        @variable(model, Ld[1:n, 1:n] >= eps(), Symmetric)  # Lower triangular matrix
        L = LinearAlgebra.LowerTriangular(Ld)
        if !isnothing(Pi)
            set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
        end


        # # INFO: Experimental
        # @variable(model, R[1:n, 1:n], Symmetric)
        # @variable(model, Rd[1:n, 1:n] >= eps(), Symmetric)  # Lower triangular matrix
        # L = LinearAlgebra.LowerTriangular(Rd)


        # INFO: Directly make P into a cholesky factorization
        #         This takes very long to solve
        # @variable(model, Ld[1:n, 1:n], Symmetric)
        # @constraint(model, [i=1:n], Ld[i, i] >= 0)
        # L = LinearAlgebra.LowerTriangular(Ld)
        # @expression(model, P, L * L')
        # if !isnothing(Pi)
        #     set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
        # end


        # # INFO: Experimental
        # @expression(model,
        #     P,
        #     -invec(inv((A ⊗ 1.0I(n)) + (1.0I(n) ⊗ A)) * vec(R), n, n)
        # )

        # # Custom/calligraphic P matrix (for the Frobenius norm)
        # PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
        # p = vec(P)
        # for j = 1:n
        #     PP[j,n^2*(j-1)+1:n^2*j] .= p
        # end
        # PP = G2E(PP)  # convert to non-redundant

        @variable(model, Z[1:n, 1:K])
        if options.is_quad && options.is_cubic
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X - Q*PP*X3)
            # @constraint(model, c[i=1:K], 
            #     Z[:,i] .== 2.0*P*A*X[:,i] + 2.0*P*F*X2[:,i] + 2.0*P*E*X3[:,i] - Q*X[:,i]*X[:,i]'*P*X[:,i] + Q*X[:,i]
            # )
            # @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X + Qtilde*X3)
        elseif options.is_quad
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + Q*X - Q*PP*X3)
            # @constraint(model, c[i=1:K],
            #     Z[:,i] .== 2.0*P*A*X[:,i] + 2.0*P*F*X2[:,i] - Q*X[:,i]*X[:,i]'*P*X[:,i] + Q*X[:,i]
            # )
            # @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + Q*X + Qtilde*X3)
        elseif options.is_cubic
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*E*X3 + Q*X - Q*PP*X3)
            # @constraint(model, c[i=1:K], 
            #     Z[:,i] .== 2.0*P*A*X[:,i] + 2.0*P*E*X3[:,i] - Q*X[:,i]*X[:,i]'*P*X[:,i] + Q*X[:,i]
            # )
            # @constraint(model, Z .== 2.0*P*A*X + 2.0*P*E*X3 + Q*X + Qtilde*X3)
        else
            @error "The system must be either quadratic, cubic, or both."
        end

        # # INFO: Experimental
        # @variable(model, Z[1:n, 1:K])
        # if options.is_quad && options.is_cubic
        #     @constraint(model, Z .== R*X .+ 2.0 .* P*F*X2 .+ 2.0 .* P*E*X3 .- Q*X*X'*P*X .+ Q*X)
        # elseif options.is_quad
        #     @constraint(model, Z .== R*X .+ 2.0 .* P*F*X2 .- Q*X*X'*P*X .+ Q*X)
        #     # @constraint(model, Z .== 2.0 .* P*A*X .+ 2.0 .* P*F*X2 .+ Q*X)
        # elseif options.is_cubic
        #     @constraint(model, Z .== R*X .+ 2.0 .* P*E*X3 .- Q*X*X'*P*X .+ Q*X)
        # else
        #     @error "The system must be either quadratic, cubic, or both."
        # end

        @objective(model, Min, sum(Z.^2))
        # @objective(model, Min, sum(sum(Z[:,i].^2) for i = 1:K))

        # Add constraints for positive definiteness:
        # Cholesky decomposition constraint: P = L * L'
        for i in 1:n
            for j in 1:n
                @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
            end
        end

        # # INFO: Experimental
        # for i in 1:n
        #     for j in 1:n
        #         @constraint(model, R[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
        #     end
        # end

    else   # SCS is okay with large objective
        model = Model(SCS.Optimizer)
        set_optimizer_attribute(model, "max_iters", options.max_iter)
        # Set up verbose or silent
        if !options.verbose
            set_silent(model)
        end 
        set_string_names_on_creation(model, false)

        @variable(model, P[1:n, 1:n], PSD)
        if !isnothing(Pi)
            set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
        end

        # # INFO: Experimental
        # @variable(model, R[1:n, 1:n], PSD)

        # # INFO: Experimental
        # @expression(model,
        #     P,
        #     -invec(inv((A ⊗ 1.0I(n)) + (1.0I(n) ⊗ A)) * vec(R), n, n)
        # )

        # # Custom/calligraphic P matrix (for the Frobenius norm)
        # PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
        # p = vec(P)
        # for j = 1:n
        #     PP[j,n^2*(j-1)+1:n^2*j] .= p
        # end
        # PP = G2E(PP)  # convert to non-redundant

        # Vectorized variables
        p = vec(P)
        q = vec(Q)
        qp = kron(q, p)
        D2 = dupmat(n, 2)
        D3 = dupmat(n, 3)
        D4 = dupmat(n, 4)

        PA = P * A 
        pa = vec(PA)
        pa = (pa' * D2)'

        PH = P * H
        ph = vec(PH)
        ph = (ph' * D3)'

        # PE = P * E
        # pe = vec(PE)

        q = (q' * D2)'
        qp = (qp' * D4)'

        if options.is_quad && options.is_cubic
            @expression(model, inside_norm, sum((2.0*p'*X2 + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X - Q*PP*X3).^2))
            # @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X - Q*PP*X3).^2))
            # @expression(model, inside_norm, 
            #     sum(sum((2.0*P*A*X[:,i] + 2.0*P*F*X2[:,i] + 2.0*P*E*X3[:,i] - Q*X[:,i]*X[:,i]'*P*X[:,i] + Q*X[:,i]).^2) for i = 1:K)
            # )
            # @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X + Qtilde*X3).^2))
        elseif options.is_quad
            @expression(model, inside_norm, sum((2.0*pa'*X2 + 2.0*ph'*X3 + q'*X2 - qp'X4).^2))
            # @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*F*X2 + Q*X - Q*PP*X3).^2))
            # @expression(model, inside_norm, 
            #     sum(sum((2.0*P*A*X[:,i] + 2.0*P*F*X2[:,i] - Q*X[:,i]*X[:,i]'*P*X[:,i] + Q*X[:,i]).^2) for i = 1:K)
            # )
            # @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*F*X2 + Q*X + Qtilde*X3).^2))
        elseif options.is_cubic
            @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*E*X3 + Q*X - Q*PP*X3).^2))
            # @expression(model, inside_norm, 
            #     sum(sum((2.0*P*A*X[:,i] + 2.0*P*E*X3[:,i] - Q*X[:,i]*X[:,i]'*P*X[:,i] + Q*X[:,i]).^2) for i = 1:K)
            # )
            # @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*E*X3 + Q*X + Qtilde*X3).^2))
        else
            @error "The system must be either quadratic, cubic, or both."
        end

        # # INFO: Experimental
        # if options.is_quad && options.is_cubic
        #     @expression(model, inside_norm, sum((R*X .+ 2.0 .* P*F*X2 .+ 2.0 .* P*E*X3 .- Q*X*X'*P*X .+ Q*X).^2))
        # elseif options.is_quad
        #     @expression(model, inside_norm, sum((R*X .+ 2.0 .* P*F*X2 .- Q*X*X'*P*X .+ Q*X).^2))
        #     # @expression(model, inside_norm, sum((2.0 .* P*A*X .+ 2.0 .* P*F*X2 .+ Q*X).^2))
        # elseif options.is_cubic
        #     @expression(model, inside_norm, sum((R*X .+ 2.0 .* P*E*X3 .- Q*X*X'*P*X .+ Q*X).^2))
        # else
        #     @error "The system must be either quadratic, cubic, or both."
        # end

        @objective(model, Min, inside_norm)

        # Add a constraint to make positive definite
        for i in 1:n
            # @constraint(model, R[i, i] >= options.α)
            @constraint(model, P[i, i] >= options.α)
        end
    end
    
    # Constraint for Lyapunov function 0 < V(x) < 1
    # @constraint(model, c[i=1:K], X[:,i]'*P*X[:,i] <= 1 - eps())
    JuMP.optimize!(model)
    P_sol = value.(P)
    return P_sol, JuMP.objective_value(model)
end


function optimize_Q(op::Operators, X::AbstractArray{T}, P::AbstractArray{T}, 
        options::LyapInf_options; Qi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    X2 = options.is_quad ? squareMatStates(X) : 0.0
    X3 = cubeMatStates(X)

    # Unpack operators
    A = op.A
    F = op.F
    E = op.E

    # Custom/calligraphic P matrix (for the Frobenius norm)
    PP = SparseMatrixCSC{Float64,Int64}(undef, n, n^3)
    p = vec(P)
    for j = 1:n
        PP[j,n^2*(j-1)+1:n^2*j] .= p
    end
    PP = G2E(PP)  # convert to non-redundant
    
    if options.optimizer in ["ipopt", "Ipopt"]  # Ipopt prefers constraints

        model = Model(Ipopt.Optimizer)
        set_optimizer_attribute(model, "max_iter", options.max_iter)
        if options.ipopt_linear_solver != "none"
            if options.HSL_lib_path != "none"
                set_attribute(model, "hsllib", options.HSL_lib_path)
            end
            set_attribute(model, "linear_solver", options.ipopt_linear_solver)
        end
        # Set up verbose or silent
        if !options.verbose
            set_silent(model)
        end
        set_string_names_on_creation(model, false)

        @variable(model, Q[1:n, 1:n], Symmetric)
        @variable(model, Rd[1:n, 1:n] >= eps(), Symmetric)  # Lower triangular matrix
        R = LinearAlgebra.LowerTriangular(Rd)
        if !isnothing(Qi)
            set_start_value.(Q, Qi)  # set initial guess for the quadratic P matrix
        end

        @variable(model, Z[1:n, 1:K])
        if options.is_quad && options.is_cubic
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X - Q*PP*X3)
        elseif options.is_quad
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + Q*X - Q*PP*X3)
        elseif options.is_cubic
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*E*X3 + Q*X - Q*PP*X3)
        else
            @error "The system must be either quadratic, cubic, or both."
        end
        @objective(model, Min, sum(Z.^2))

        # Add constraints for positive definiteness:
        # Cholesky decomposition constraint: Q = R * R'
        for i in 1:n
            for j in 1:n
                @constraint(model, Q[i, j] == sum(R[i, k] * R[j, k] for k in 1:min(i, j)))
            end
        end

    else   # SCS is okay with large objective
        model = Model(SCS.Optimizer)
        set_optimizer_attribute(model, "max_iters", options.max_iter)

        @variable(model, Q[1:n, 1:n], PSD)
        if !isnothing(Qi)
            set_start_value.(Q, Qi)  # set initial guess for the quadratic P matrix
        end

        # Set up verbose or silent
        if !options.verbose
            set_silent(model)
        end
        set_string_names_on_creation(model, false)
        if options.is_quad && options.is_cubic
            @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X - Q*PP*X3).^2))
        elseif options.is_quad
            @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*F*X2 + Q*X - Q*PP*X3).^2))
        elseif options.is_cubic
            @expression(model, inside_norm, sum((2.0*P*A*X + 2.0*P*E*X3 + Q*X - Q*PP*X3).^2))
        else
            @error "The system must be either quadratic, cubic, or both."
        end
        @objective(model, Min, inside_norm)

        # Add a constraint to make positive definite
        for i in 1:n
            @constraint(model, Q[i, i] >= options.β)
        end
    end

    JuMP.optimize!(model)
    Q_sol = value.(Q)
    return Q_sol, JuMP.objective_value(model)
end


function optimize_PQ(op::Operators, X::AbstractArray{T}, options::LyapInf_options; 
        Pi=nothing, Qi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    X2 = options.is_quad ? squareMatStates(X) : 0.0
    X3 = cubeMatStates(X)

    # Unpack operators
    A = op.A 
    F = op.F
    E = op.E

    # if options.optimizer in ["ipopt", "Ipopt"]  # Ipopt prefers constraints

    model = Model(Ipopt.Optimizer)
    set_optimizer_attribute(model, "max_iter", options.max_iter)
    if options.ipopt_linear_solver != "none"
        if options.HSL_lib_path != "none"
            set_attribute(model, "hsllib", options.HSL_lib_path)
        end
        set_attribute(model, "linear_solver", options.ipopt_linear_solver)
    end
    # Set up verbose or silent
    if !options.verbose
        set_silent(model)
    end 
    set_string_names_on_creation(model, false)
    
    # P matrix
    @variable(model, P[1:n, 1:n], Symmetric)
    @variable(model, Ld[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
    L = LinearAlgebra.LowerTriangular(Ld)
    if !isnothing(Pi)
        set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
    end

    # Custom/calligraphic P matrix (for the Frobenius norm)
    PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
    p = vec(P)
    for j = 1:n
        PP[j,n^2*(j-1)+1:n^2*j] .= p
    end
    PP = G2E(PP)  # convert to non-redundant

    # Q matrix
    @variable(model, Q[1:n, 1:n], Symmetric)
    @variable(model, Rd[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
    R = LinearAlgebra.LowerTriangular(Rd)
    if !isnothing(Qi)
        set_start_value.(Q, Qi)  # set initial guess for the quadratic P matrix
    end

    # Objective
    @variable(model, Z[1:n, 1:K])
    if options.is_quad && options.is_cubic
        @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X - Q*PP*X3)
    elseif options.is_quad
        @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + Q*X - Q*PP*X3)
    elseif options.is_cubic
        @constraint(model, Z .== 2.0*P*A*X + 2.0*P*E*X3 + Q*X - Q*PP*X3)
    else
        @error "The system must be either quadratic, cubic, or both."
    end
    @objective(model, Min, sum(Z.^2))

    # Add constraints for positive definiteness:
    # Cholesky decomposition constraint: P = L * L' and Q = R * R'
    for i in 1:n
        for j in 1:n
            @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
            @constraint(model, Q[i, j] == sum(R[i, k] * R[j, k] for k in 1:min(i, j)))
        end
    end

    # else   # SCS is okay with large objective
    #     model = Model(SCS.Optimizer)
    #     set_optimizer_attribute(model, "max_iters", options.max_iter)
    #     # Set up verbose or silent
    #     if !options.verbose
    #         set_silent(model)
    #     end 
    #     set_string_names_on_creation(model, false)

    #     @variable(model, P[1:n, 1:n], PSD)
    #     @variable(model, Q[1:n, 1:n], PSD)
    #     if !isnothing(Pi)
    #         set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
    #     end
    #     if !isnothing(Qi)
    #         set_start_value.(Q, Qi)  # set initial guess for the quadratic P matrix
    #     end

    #     if options.is_quad && options.is_cubic
    #         @expression(model, inside_norm, sum((2.0 .* P*A*X .+ 2.0 .* P*F*X2 .+ 2.0 .* P*E*X3 .- Q*X*X'*P*X .+ Q*X).^2))
    #     elseif options.is_quad
    #         @expression(model, inside_norm, sum((2.0 .* P*A*X .+ 2.0 .* P*F*X2 .- Q*X*X'*P*X .+ Q*X).^2))
    #     elseif options.is_cubic
    #         @expression(model, inside_norm, sum((2.0 .* P*A*X .+ 2.0 .* P*E*X3 .- Q*X*X'*P*X .+ Q*X).^2))
    #     else
    #         @error "The system must be either quadratic, cubic, or both."
    #     end

    #     # @expression(
    #     #     model, 
    #     #     inside_norm,
    #     #     sum((2.0 .*P*A*X .+ 2.0 .*P*F*X2 .- Q*X*X'*P*X .+ Q*X).^2) 
    #     # )  
    #     @objective(model, Min, inside_norm)

    #     # Add a constraint to make A positive definite
    #     for i in 1:n
    #         @constraint(model, P[i, i] >= options.α)
    #         @constraint(model, Q[i, i] >= options.β)
    #     end
    # end
    
    JuMP.optimize!(model)
    P_sol = value.(P)
    Q_sol = value.(Q)
    return P_sol, Q_sol, JuMP.objective_value(model)
end


function lyapinf(
    op::Operators,  # Linear and Quadratic operators
    X::AbstractArray{T},  # state trajectory data
    options::LyapInf_options;   # Options for the optimization
    Pi=nothing,  # Initial P matrix for the optimization
    Qi=nothing   # Initial Q matrix for the optimization
) where {T<:Real}
    # Convergence metrics
    Jzubov_lm1 = 0  # Jzubov(l-1)
    check = 0    # run a few extra iterations to make sure the error is decreasing

    # Initialize the best return
    # Pbest = nothing
    # Qbest = nothing
    # ∇Jzubovbest = nothing

    # Initialize P and Q
    N = size(op.A,1)
    Q = isnothing(Qi) ? 1.0I(N) : Qi
    P = isnothing(Pi) ? 1.0I(N) : Pi

    if options.optimize_PandQ == "alternate"
        for l in 1:options.opt_max_iter
            # Optimize for the P matrix
            P, Jzubov = optimize_P(op, X, Q, options; Pi=Pi)
            λ_P = eigvals(P)
            λ_P_real = real.(λ_P) 
            Pi = P 

            # Optimize for the Q matrix
            Q, _ = optimize_Q(op, X, P, options; Qi=Qi)
            λ_Q = eigvals(Q)
            λ_Q_real = real.(λ_Q)
            Qi = Q

            # Compute some metrics to check the convergence
            diff_P = norm(P - P', 2)
            diff_Q = norm(Q - Q', 2)

            # Compute the gradient of the objective value
            ∇Jzubov = abs(Jzubov - Jzubov_lm1) 

            # Logging
            @info """[LyapInf Iteration $l: Alternating Optimization of P and Q]
            Objective value:                     $(Jzubov)
            Gradient of Objective value:         $(∇Jzubov)
            ||P - P'||_F:                        $(diff_P)
            ||Q - Q'||_F:                        $(diff_Q)
            eigenvalues of P:                    $(round.(λ_P; sigdigits=4))
            # of Real(λp) <= 0:                  $(count(i->(i <= 0), λ_P_real))
            eigenvalues of Q:                    $(round.(λ_Q; digits=4))
            # of Real(λq) <= 0:                  $(count(i->(i <= 0), λ_Q_real))
            dimension:                           $(N)
            α:                                   $(options.α)
            β:                                   $(options.β)
            """

            # Save the best one and adjust the P and Q if needed for negative eigenvalues
            if all(λ_P_real .> 0) && all(λ_Q_real .> 0)
                # if Jzubov < Jzubov_lm1
                #     Pbest = P
                #     Qbest = Q
                #     ∇Jzubovbest = ∇Jzubov
                # end
            elseif all(λ_P_real .> 0)
                @info "Negative eigenvalues in Q. Adjusting Q."
                tmp = λ_Q_real[λ_Q_real .< 0]
                λneg = minimum(tmp)
                Q += eps(10^(1.1*log10(abs(λneg)/eps())))*I
            elseif all(λ_Q_real .> 0)
                @info "Negative eigenvalues in P. Adjusting P."
                tmp = λ_P_real[λ_P_real .< 0]
                λneg = minimum(tmp)
                P += eps(10^(1.1*log10(abs(λneg)/eps())))*I
            else
                @info "Negative eigenvalues in both P and Q. Adjusting both."
                tmp = λ_Q_real[λ_Q_real .< 0]
                λneg = minimum(tmp)
                Q += eps(10^(1.1*log10(abs(λneg)/eps())))*I

                tmp = λ_P_real[λ_P_real .< 0]
                λneg = minimum(tmp)
                P += eps(10^(1.1*log10(abs(λneg)/eps())))*I
            end

            # Update the convergence metric
            Jzubov_lm1 = Jzubov 

            # Check if the resulting P satisfies the tolerance
            if diff_P < options.δS && diff_Q < options.δS && all(λ_P_real .> 0) && all(λ_Q_real .> 0) && ∇Jzubov < options.δJ
                check += 1
                if check == options.extra_iter
                    return P, Q, Jzubov, ∇Jzubov
                end
            else
                check = 0  # reset if not converging continuously
            end    
            
            # If the optimization did not end before the maximum iteration assign what we have best for now
            if l == options.opt_max_iter
                # if (@isdefined Pbest)
                #     @info "Maximum iterations reached. Returning the best result so far."
                #     return Pbest, Qbest, Jzubov, ∇Jzubovbest
                # else
                #     @info "Maximum iterations reached. Returning the last result."
                #     return P, Q, Jzubov, ∇Jzubov
                # end
                @info "Maximum iterations reached. Returning the last result."
                return P, Q, Jzubov, ∇Jzubov
            end
        end
    elseif options.optimize_PandQ == "P"
        # Optimize for the P matrix
        P, Jzubov = optimize_P(op, X, Q, options; Pi=Pi)
        λ_P = eigen(P).values
        λ_P_real = real.(λ_P) 
        diff_P = norm(P - P', 2)

        # Logging
        @info """[LyapInf: Optimize P only]
        Objective value:                     $(Jzubov)
        ||P - P'||_F:                        $(diff_P)
        eigenvalues of P:                    $(round.(λ_P; sigdigits=4))
        # of Real(λp) <= 0:                  $(count(i->(i <= 0), λ_P_real))
        dimension:                           $(N)
        α:                                   $(options.α)
        """
        return P, Q, Jzubov, nothing

    elseif options.optimize_PandQ == "joint"
        # Optimize for the P matrix
        P, Q, Jzubov = optimize_PQ(op, X, options; Pi=Pi, Qi=Qi)
        λ_P = eigen(P).values
        λ_P_real = real.(λ_P) 
        λ_Q = eigen(Q).values
        λ_Q_real = real.(λ_Q)
        diff_P = norm(P - P', 2)
        diff_Q = norm(Q - Q', 2)

        # Logging
        @info """[LyapInf: Optimize P and Q together]
        Objective value:                     $(Jzubov)
        ||P - P'||_F:                        $(diff_P)
        ||Q - Q'||_F:                        $(diff_Q)
        eigenvalues of P:                    $(round.(λ_P; sigdigits=4))
        # of Real(λp) <= 0:                  $(count(i->(i <= 0), λ_P_real))
        eigenvalues of Q:                    $(round.(λ_Q; digits=4))
        # of Real(λq) <= 0:                  $(count(i->(i <= 0), λ_Q_real))
        dimension:                           $(N)
        α:                                   $(options.α)
        β:                                   $(options.β)
        """
        return P, Q, Jzubov, nothing
    end
end
