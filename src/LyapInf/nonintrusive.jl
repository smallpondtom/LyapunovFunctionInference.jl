export NILyapInf_options, nilyapinf

""" 
    Options for Non-Intrusive Lyapunov Function Inference (NILyapInf)

# Fields
- α::Real: Eigenvalue shift parameter for P
- β::Real: Eigenvalue shift parameter for Q
- δS::Real: Symmetricity tolerance for P
- δJ::Real: Gradient of objective value tolerance for the optimization
- max_iter::Int: Maximum number of iterations for the optimization
- opt_max_iter::Int: Maximum number of iterations for the solving for both P and Q in loop
- extra_iter::Int: Number of extra iterations to run after the optimization has converged
- optimizer::String: Optimizer to use for the optimization
- ipopt_linear_solver::String: Linear solver for Ipopt
- verbose::Bool: Enable verbose output for the optimization
- optimize_PandQ::String: Optimize both P and Q
- HSL_lib_path::String: Path to the HSL library

# Notes
- `optimize_PandQ` options are: P, both, and together.
- `optimizer` options are: Ipopt and SCS.
- SCS does not support optimizing P and Q together.

# Examples
```julia
options = NILyapInf_options(
    α=1e-4,
    β=1e-4,
    δS=1e-5,
    δJ=1e-3,
    max_iter=100000,
    opt_max_iter=100,
    extra_iter=3,
    optimizer="SCS",
    ipopt_linear_solver="none",
    verbose=false,
    optimize_PandQ="P",
    HSL_lib_path="none"
)
```
"""
@with_kw mutable struct NILyapInf_options 
    α::Real                     = 1e-4     # Eigenvalue shift parameter for P
    β::Real                     = 1e-4     # Eigenvalue shift parameter for Q
    δS::Real                    = 1e-5     # Symmetricity tolerance for P
    δJ::Real                    = 1e-3     # Objective value tolerance for the optimization
    max_iter::Int               = 100000   # Maximum number of iterations for the optimization
    opt_max_iter::Int           = 100      # Maximum number of iterations for the solving for both P and Q in loop
    extra_iter::Int             = 3        # Number of extra iterations to run after the optimization has converged
    optimizer::String           = "SCS"    # Optimizer to use for the optimization
    ipopt_linear_solver::String = "none"   # Linear solver for Ipopt
    verbose::Bool               = false    # Enable verbose output for the optimization
    optimize_PandQ::String      = "P"      # Optimize both P and Q 
    HSL_lib_path::String        = "none"   # Path to the HSL library
    assume_nonorthogonal::Bool  = false    # Assume non-orthogonal x^T in the optimization

    @assert (optimize_PandQ in ["P", "joint", "alternate"]) "Optimize P and Q options are: P, joint, and alternate."
    @assert (optimizer in ["ipopt", "Ipopt", "SCS"]) "Optimizer options are: Ipopt and SCS."
    @assert !(optimizer == "SCS" && optimize_PandQ == "joint") "SCS does not support optimizing P and Q together."
end


"""
$(SIGNATURES)

Compute the column-wise Kronecker product of Xdot and X: Xdot ⊗ X
"""
function xdot_kron_x(Xdot, X)
    function vec_col(xdot, x)
        return xdot ⊗ x
    end
    tmp = vec_col.(eachcol(Xdot), eachcol(X))
    return reduce(hcat, tmp)
end


"""
$(SIGNATURES)

Compute the column-wise Kronecker product of X and Xdot: X ⊗ Xdot
"""
function x_kron_xdot(Xdot, X)
    function vec_col(x, xdot)
        return x ⊗ xdot
    end
    tmp = vec_col.(eachcol(X), eachcol(Xdot))
    return reduce(hcat, tmp)
end


"""
    optimize_P(X, Xdot, Q, options; Pi=nothing) → P, cost

Optimize the P matrix for the NILyapInf method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `Q::AbstractArray{T}`: Q matrix of auxiliary function
- `options::NILyapInf_options`: Options for the optimization
- `Pi::AbstractArray{T}`: Initial P matrix for the optimization

# Output
- `P::AbstractArray{T}`: Optimized P matrix
- `cost::Real`: Objective value of the optimization
"""
function optimize_P(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray{T}, 
        options::NILyapInf_options; Pi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

    if options.assume_nonorthogonal
        X3 = unique_kron_snapshot_matrix(X, 3)  # Cubic snapshot matrix (non-redundant)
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

        @variable(model, P[1:n, 1:n], Symmetric)
        @variable(model, Ld[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
        L = LinearAlgebra.LowerTriangular(Ld)
        if !isnothing(Pi)
            set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
        end

        # Custom/calligraphic P matrix (for the Frobenius norm)
        if options.assume_nonorthogonal
            PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
            p = vec(P)
            for j = 1:n
                PP[j,n^2*(j-1)+1:n^2*j] .= p
            end
            PP = eliminate(PP,3)  # convert to non-redundant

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
        # Cholesky decomposition constraint: P = L * L'
        for i in 1:n
            for j in 1:n
                @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
            end
        end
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

        if options.assume_nonorthogonal
            # Custom/calligraphic P matrix (for the Frobenius norm)
            PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
            p = vec(P)
            for j = 1:n
                PP[j,n^2*(j-1)+1:n^2*j] .= p
            end
            PP = eliminate(PP,3)  # convert to non-redundant

            @expression(model, inside_norm, sum((2.0*P*Xdot + Q*X - Q*PP*X3).^2))  
            @objective(model, Min, inside_norm)
        else
            p = vec(P)
            q = vec(Q)
            qp = Matrix(q ⊗ p)
            q = (q' * D2)'  # make it non-redundant
            qp = (qp' * D4)'  # make it non-redundant

            @expression(model, inside_norm, sum((p'*(XdX + XXd) + q'*X2 - qp'*X4).^2))  
            @objective(model, Min, inside_norm)
        end

        # Add a constraint to make A positive definite
        for i in 1:n
            @constraint(model, P[i, i] >= options.α)
        end
    end
    
    JuMP.optimize!(model)
    P_sol = value.(P)
    return P_sol, JuMP.objective_value(model)
end


"""
    optimize_Q(X, Xdot, P, options; Qi=nothing) → Q, cost

Optimize the Q matrix for the NILyapInf method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `P::AbstractArray{T}`: P matrix of Lyapunov function
- `options::NILyapInf_options`: Options for the optimization
- `Qi::AbstractArray{T}`: Initial Q matrix for the optimization

# Output
- `Q::AbstractArray{T}`: Optimized Q matrix
- `cost::Real`: Objective value of the optimization
"""
function optimize_Q(X::AbstractArray{T}, Xdot::AbstractArray{T}, P::AbstractArray{T}, 
        options::NILyapInf_options; Qi=nothing) where {T<:Real}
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


"""
    optimize_PQ(X, Xdot, options; Pi=nothing, Qi=nothing) → P, Q, cost

Optimize the P and Q matrices for the NILyapInf method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `options::NILyapInf_options`: Options for the optimization
- `Pi::AbstractArray{T}`: Initial P matrix for the optimization
- `Qi::AbstractArray{T}`: Initial Q matrix for the optimization

# Output
- `P::AbstractArray{T}`: Optimized P matrix
- `Q::AbstractArray{T}`: Optimized Q matrix
- `cost::Real`: Objective value of the optimization
"""
function optimize_PQ(X::AbstractArray{T}, Xdot::AbstractArray{T}, options::NILyapInf_options; 
        Pi=nothing, Qi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

    if options.assume_nonorthogonal
        X3 = unique_kron_snapshot_matrix(X, 3)  # Cubic snapshot matrix (non-redundant)
    else
        XdX = xdot_kron_x(Xdot, X)  # Xdot ⊗ X  (redundant)
        XXd = x_kron_xdot(Xdot, X)  # X ⊗ Xdot  (redundant)

        X2 = unique_kron_snapshot_matrix(X, 2)  # Quadratic snapshot matrix (non-redundant)
        X4 = unique_kron_snapshot_matrix(X, 4)  # Quartic snapshot matrix (non-redundant)
        D2 = dupmat(n, 2)  # Duplicate matrix for quadratic terms
        D4 = dupmat(n, 4)  # Duplicate matrix for quartic terms
    end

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

    # Q matrix
    @variable(model, Q[1:n, 1:n], Symmetric)
    @variable(model, Rd[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
    R = LinearAlgebra.LowerTriangular(Rd)
    if !isnothing(Qi)
        set_start_value.(Q, Qi)  # set initial guess for the quadratic P matrix
    end

    if options.assume_nonorthogonal
        # Custom/calligraphic P matrix (for the Frobenius norm)
        PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
        p = vec(P)
        for j = 1:n
            PP[j,n^2*(j-1)+1:n^2*j] .= p
        end
        PP = G2E(PP)  # convert to non-redundant

        # Objective
        @variable(model, Z[1:n, 1:K])
        @constraint(
            model, 
            Z .== 2.0*P*Xdot + Q*X - Q*PP*X3
        )
        @objective(model, Min, sum(Z.^2))
    else
        # Vectorized components
        p = vec(P)
        q = vec(Q)
        qp = Matrix(q ⊗ p)
        q = (q' * D2)'  # make it non-redundant
        qp = (qp' * D4)'  # make it non-redundant

        @variable(model, Z)
        @constraint(
            model, 
            Z .== 2.0*p'*(XdX + XXd) + q'*X2 - qp'*X4
        )
        @objective(model, Min, sum(Z^2))
    end

    # Add constraints for positive definiteness:
    # Cholesky decomposition constraint: P = L * L' and Q = R * R'
    for i in 1:n
        for j in 1:n
            @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
            @constraint(model, Q[i, j] == sum(R[i, k] * R[j, k] for k in 1:min(i, j)))
        end
    end
    
    JuMP.optimize!(model)
    P_sol = value.(P)
    Q_sol = value.(Q)
    return P_sol, Q_sol, JuMP.objective_value(model)
end


"""
    nilyapinf(X, Xdot, options; Pi=nothing, Qi=nothing) → P, Q, cost, ∇cost

Infer the Lyapunov function using the Non-Intrusive Lyapunov Function Inference (NILyapInf) method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `options::NILyapInf_options`: Options for the optimization
- `Pi::AbstractArray{T}`: Initial P matrix for the optimization
- `Qi::AbstractArray{T}`: Initial Q matrix for the optimization

# Output
- `P::AbstractArray{T}`: Optimized P matrix
- `Q::AbstractArray{T}`: Optimized Q matrix
- `cost::Real`: Objective value of the optimization
- `∇cost::Real`: Gradient of the objective value
"""
function nilyapinf(
    X::AbstractArray{T},  # state trajectory data
    Xdot::AbstractArray{T},  # state trajectory derivative data
    options::NILyapInf_options;   # Options for the optimization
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
    N = size(X,1)
    Q = isnothing(Qi) ? 1.0I(N) : Qi
    P = isnothing(Pi) ? 1.0I(N) : Pi

    if options.optimize_PandQ == "alternate"
        for l in 1:options.opt_max_iter
            # Optimize for the P matrix
            P, Jzubov = optimize_P(X, Xdot, Q, options; Pi=Pi)
            λ_P = eigvals(P)
            λ_P_real = real.(λ_P) 
            Pi = P 

            # Optimize for the Q matrix
            Q, _ = optimize_Q(X, Xdot, P, options; Qi=Qi)
            λ_Q = eigvals(Q)
            λ_Q_real = real.(λ_Q)
            Qi = Q

            # Compute some metrics to check the convergence
            diff_P = norm(P - P', 2)
            diff_Q = norm(Q - Q', 2)
            
            # Compute the gradient of the objective function
            ∇Jzubov = abs(Jzubov - Jzubov_lm1) 

            # Logging
            @info """[NI-LyapInf Iteration $l: Alternating Optimization of P and Q]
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
                #     @info "Maximum iteration reached. Returning the best result so far."
                #     return Pbest, Qbest, Jzubov, ∇Jzubovbest
                # else
                #     @info "Maximum iteration reached. Returning the last result."
                #     return P, Q, Jzubov, ∇Jzubov
                # end
                @info "Maximum iteration reached. Returning the last result."
                return P, Q, Jzubov, ∇Jzubov
            end
        end
    elseif options.optimize_PandQ == "P"
        # Optimize for the P matrix
        P, Jzubov = optimize_P(X, Xdot, Q, options; Pi=Pi)
        λ_P = eigen(P).values
        λ_P_real = real.(λ_P) 
        diff_P = norm(P - P', 2)

        # Logging
        @info """[NILyapInf: Optimize P only]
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
        P, Q, Jzubov = optimize_PQ(X, Xdot, options; Pi=Pi, Qi=Qi)
        λ_P = eigen(P).values
        λ_P_real = real.(λ_P) 
        λ_Q = eigen(Q).values
        λ_Q_real = real.(λ_Q)
        diff_P = norm(P - P', 2)
        diff_Q = norm(Q - Q', 2)

        # Logging
        @info """[NILyapInf: Optimize P and Q together]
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

