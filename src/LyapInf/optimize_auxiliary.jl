"""
    optimize_auxiliary(X, Xdot, P, options; Qi=nothing) → Q, cost

Optimize the auxiliary function (matrix) for the black-box method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `P::AbstractArray{T}`: P matrix of Lyapunov function
- `options::LyapInfOptions`: Options for the optimization
- `Qi::AbstractArray{T}`: Initial Q matrix for the optimization

# Output
- `Q::AbstractArray{T}`: Optimized Q matrix
- `cost::Real`: Objective value of the optimization
"""
function optimize_auxiliary(X::AbstractArray{T}, Xdot::AbstractArray{T}, P::AbstractArray{T}, 
        options::LyapInfOptions; Qi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

    if options.assume_nonorthogonal
        X3 = unique_kron_snapshot_matrix(X, 3)  # Cubic snapshot matrix (non-redundant)

        # Custom/caligraphic P matrix (for the Frobenius norm)
        PP = SparseMatrixCSC{Float64,Int64}(undef, n, n^3)
        p = vec(P)
        for j = 1:n
            PP[j,n^2*(j-1)+1:n^2*j] .= p
        end
        PP = G2E(PP)  # convert to non-redundant
    else
        XdX = xdot_kron_x(Xdot, X)  # Xdot ⊗ X  (redundant)
        XXd = x_kron_xdot(Xdot, X)  # X ⊗ Xdot  (redundant)

        X2 = unique_kron_snapshot_matrix(X, 2)  # Quadratic snapshot matrix (non-redundant)
        X4 = unique_kron_snapshot_matrix(X, 4)  # Quartic snapshot matrix (non-redundant)
        D2 = dupmat(n, 2)  # Duplicate matrix for quadratic terms
        D4 = dupmat(n, 4)  # Duplicate matrix for quartic terms
    end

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
        @variable(model, Rd[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
        R = LinearAlgebra.LowerTriangular(Rd)
        if !isnothing(Qi)
            set_start_value.(Q, Qi)  # set initial guess for the quadratic P matrix
        end

        if options.assume_nonorthogonal 
            @variable(model, Z[1:n, 1:K])
            @constraint(model, Z .== 2.0*P*Xdot + Q*X - Q*PP*X3)
            @objective(model, Min, sum(Z.^2))
        else
            # Vectorized components
            p = vec(P)
            q = vec(Q)
            qp = Matrix(q ⊗ p)
            q = (q' * D2)'  # make it non-redundant
            qp = (qp' * D4)'  # make it non-redundant

            @variable(model, Z)
            @constraint(model, Z .== p'*(XdX + XXd) + q'*X2 - qp'*X4)
            @objective(model, Min, sum(Z^2))
        end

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

        if options.assume_nonorthogonal
            @expression(model, inside_norm, sum((2.0*P*Xdot + Q*X - Q*PP*X3).^2))  
            @objective(model, Min, inside_norm)
        else
            # Vectorized components
            p = vec(P)
            q = vec(Q)
            qp = Matrix(q ⊗ p)
            q = (q' * D2)'  # make it non-redundant
            qp = (qp' * D4)'  # make it non-redundant

            @expression(model, inside_norm, sum((p'*(XdX + XXd) + q'*X2 - qp'*X4).^2))
            @objective(model, Min, inside_norm)
        end

        # Add a constraint to make positive definite
        for i in 1:n
            @constraint(model, Q[i, i] >= options.β)
        end
    end

    # @constraint(model, X'*P*X .<= 1 - eps())
    JuMP.optimize!(model)
    Q_sol = value.(Q)
    return Q_sol, JuMP.objective_value(model)
end


function optimize_auxiliary(op::Operators, X::AbstractArray{T}, P::AbstractArray{T}, 
        options::LyapInfOptions; Qi=nothing) where {T<:Real}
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