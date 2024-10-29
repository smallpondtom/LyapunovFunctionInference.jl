"""
    optimize_lyapunov(X, Xdot, Q, options; Pi=nothing) → P, cost

Optimize the Lypuanov function (matrix) for black-box method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `Q::AbstractArray{T}`: Q matrix of auxiliary function
- `options::LyapInfOptions`: Options for the optimization
- `Pi::AbstractArray{T}`: Initial P matrix for the optimization

# Output
- `P::AbstractArray{T}`: Optimized P matrix
- `cost::Real`: Objective value of the optimization
"""
function optimize_lyapunov(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray{T}, 
        options::LyapInfOptions; Pi=nothing) where {T<:Real}
    
    # Housekeeping checks
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

    if options.assume_nonorthogonal
        X3 = unique_kron_snapshot_matrix(X, 3)  # Cubic snapshot matrix (non-redundant)
    else
        # Need these matrices for all polynomial_order
        X2 = unique_kron_snapshot_matrix(X, 2)  # Quadratic snapshot matrix (non-redundant)
        X4 = unique_kron_snapshot_matrix(X, 4)  # Quartic snapshot matrix (non-redundant)
        C2 = circulant_kron_snapshot_matrix(Xdot, X; redundant=false)  # C2(Xdot,X) = Xdot ⊗ X + X ⊗ Xdot  (non-redundant)
        D2 = dupmat(n, 2)  # Duplication matrix for quadratic terms
        D4 = dupmat(n, 4)  # Duplication matrix for quartic terms

        if options.polynomial_order == 3  # Third order
            X5 = unique_kron_snapshot_matrix(X, 5)  # Quintic snapshot matrix (non-redundant)
            C3 = circulant_kron_snapshot_matrix(Xdot, X, X; redundant=false)  # C3(Xdot,X) = Xdot ⊛ X ⊛ X  (non-redundant)
            D3 = dupmat(n, 3)  # Duplication matrix for cubic terms
            D5 = dupmat(n, 5)  # Duplication matrix for quintic terms
        elseif options.polynomial_order == 4  # Fourth order
            X5 = unique_kron_snapshot_matrix(X, 5)  # Quintic snapshot matrix (non-redundant)
            X6 = unique_kron_snapshot_matrix(X, 6)  # Sextic snapshot matrix (non-redundant)
            C3 = circulant_kron_snapshot_matrix(Xdot, X, X; redundant=false)  # C3(Xdot,X) = Xdot ⊛ X ⊛ X  (non-redundant)
            C4 = circulant_kron_snapshot_matrix(Xdot, X, X, X; redundant=false)  # C4(Xdot,X) = Xdot ⊛ X ⊛ X ⊛ X  (non-redundant)
            D3 = dupmat(n, 3)  # Duplication matrix for cubic terms
            D4 = dupmat(n, 4)  # Duplication matrix for quartic terms
            D5 = dupmat(n, 5)  # Duplication matrix for quintic terms
            D6 = dupmat(n, 6)  # Duplication matrix for sextic terms
        elseif options.polynomial_order > 4
            error("Currently, only polynomial_order 2, 3, and 4 are supported.")
        end
    end

    if options.optimizer in ["ipopt", "Ipopt"] 
    #=================#
    ###### Ipopt ######
    #=================#
        # INFO: THE IPOPT METHOD REQUIRES UPDATE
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
            pT = p' * D2  # make it non-redundant and transposed
            qT = q' * D2  # make it non-redundant and transposed
            qpT = qp' * D4  # make it non-redundant and transposed

            @variable(model, Z)
            @constraint(model, Z .== pT*XdX_p_XXd + qT*X2 - qpT*X4)
            @objective(model, Min, sum(Z^2))
        end

        # Add constraints for positive definiteness:
        # Cholesky decomposition constraint: P = L * L'
        for i in 1:n
            for j in 1:n
                @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
            end
        end
    else 
    #===============#
    ###### SCS ######
    #===============#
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

        # INFO: EXPERIMENTAL
        # Higher order Lyapunov function
        if options.polynomial_order >= 3
            P3 = Array{JuMP.AffExpr,2}(undef,n,n^2)
            for i in 1:n
                P3[i,:] = vec(@variable(model, [1:n,1:n], PSD))'
            end
            p3 = vec(P3)
        end
        if options.polynomial_order == 4
            P4 = Array{JuMP.AffExpr,2}(undef,n,n^3)
            for i in 1:n
                tmp = Array{JuMP.AffExpr,2}(undef,n,n^2)
                for j in 1:n
                    tmp[j,:] = vec(@variable(model, [1:n,1:n], PSD))'
                end
                P4[i,:] = vec(tmp)'
            end
            p4 = vec(P4)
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
            pT = p' * D2  # make it non-redundant and transposed
            qT = q' * D2  # make it non-redundant and transposed
            qpT = qp' * D4  # make it non-redundant and transposed

            # INFO: Experimental
            if options.polynomial_order == 3
                p3T = p3' * D3  # make it non-redundant and transposed
                qp3 = Matrix(q ⊗ p3)
                qp3T = qp3' * D5
                @expression(
                    model, inside_norm, 
                    sum((pT*C2 + p3T*C3 + qT*X2 - qpT*X4 - qp3T*X5).^2)
                )
            elseif options.polynomial_order == 4
                p3T = p3' * D3  # make it non-redundant and transposed
                qp3 = Matrix(q ⊗ p3)
                qp3T = qp3' * D5

                p4T = p4' * D4  # make it non-redundant and transposed
                qp4 = Matrix(q ⊗ p4)
                qp4T = qp4' * D6
                @expression(
                    model, inside_norm, 
                    sum((pT*C2 + p3T*C3 + p4T*C4 + qT*X2 - qpT*X4 - qp3T*X5 - qp4T*X6).^2)
                )
            else
                @expression(model, inside_norm, sum((pT*C2 + qT*X2 - qpT*X4).^2))
            end

            # @expression(model, inside_norm, sum((pT*XdX_p_XXd + qT*X2 - qpT*X4).^2))  
            JuMP.@objective(model, Min, inside_norm)
        end

        # Add a constraint to make A positive definite
        for i in 1:n
            JuMP.@constraint(model, P[i, i] >= options.α)
        end
    end
    
    JuMP.optimize!(model)
    if options.polynomial_order == 2
        P_sol = value.(P)
    else 
        P2 = value.(P)
        if options.polynomial_order == 3
            P3 = value.(P3)
            P_sol = [P2, P3]
        elseif options.polynomial_order == 4
            P3 = value.(P3)
            P4 = value.(P4)
            P_sol = [P2, P3, P4]
        end
    end
    return P_sol, JuMP.objective_value(model)
end

# function optimize_lyapunov(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray{T}, 
#         options::LyapInfOptions; Pi=nothing) where {T<:Real}
#     n, K = size(X)
#     @assert n < K "The number of states must be less than the number of time steps."
#     @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

#     if options.assume_nonorthogonal
#         X3 = unique_kron_snapshot_matrix(X, 3)  # Cubic snapshot matrix (non-redundant)
#     else
#         X2 = unique_kron_snapshot_matrix(X, 2)  # Quadratic snapshot matrix (non-redundant)
#         X4 = unique_kron_snapshot_matrix(X, 4)  # Quartic snapshot matrix (non-redundant)
#         XdX_p_XXd = circulant_kron_snapshot_matrix(Xdot, X; redundant=false)  # Xdot ⊗ X + X ⊗ Xdot  (non-redundant)

#         D2 = dupmat(n, 2)  # Duplication matrix for quadratic terms
#         D4 = dupmat(n, 4)  # Duplication matrix for quartic terms
#     end

#     if options.optimizer in ["ipopt", "Ipopt"]  # Ipopt prefers constraints
#         model = Model(Ipopt.Optimizer)
#         set_optimizer_attribute(model, "max_iter", options.max_iter)
#         if options.ipopt_linear_solver != "none"
#             if options.HSL_lib_path != "none"
#                 set_attribute(model, "hsllib", options.HSL_lib_path)
#             end
#             set_attribute(model, "linear_solver", options.ipopt_linear_solver)
#         end
#         # Set up verbose or silent
#         if !options.verbose
#             set_silent(model)
#         end 
#         set_string_names_on_creation(model, false)

#         @variable(model, P[1:n, 1:n], Symmetric)
#         @variable(model, Ld[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
#         L = LinearAlgebra.LowerTriangular(Ld)
#         if !isnothing(Pi)
#             set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
#         end

#         # Custom/calligraphic P matrix (for the Frobenius norm)
#         if options.assume_nonorthogonal
#             PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
#             p = vec(P)
#             for j = 1:n
#                 PP[j,n^2*(j-1)+1:n^2*j] .= p
#             end
#             PP = eliminate(PP,3)  # convert to non-redundant

#             @variable(model, Z[1:n, 1:K])
#             @constraint(model, Z .== 2.0*P*Xdot + Q*X - Q*PP*X3)
#             @objective(model, Min, sum(Z.^2))
#         else
#             # Vectorized components
#             p = vec(P)
#             q = vec(Q)
#             qp = Matrix(q ⊗ p)
#             pT = p' * D2  # make it non-redundant and transposed
#             qT = q' * D2  # make it non-redundant and transposed
#             qpT = qp' * D4  # make it non-redundant and transposed

#             @variable(model, Z)
#             @constraint(model, Z .== pT*XdX_p_XXd + qT*X2 - qpT*X4)
#             @objective(model, Min, sum(Z^2))
#         end


#         # Add constraints for positive definiteness:
#         # Cholesky decomposition constraint: P = L * L'
#         for i in 1:n
#             for j in 1:n
#                 @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
#             end
#         end
#     else   # SCS is okay with large objective
#         model = Model(SCS.Optimizer)
#         set_optimizer_attribute(model, "max_iters", options.max_iter)
#         # Set up verbose or silent
#         if !options.verbose
#             set_silent(model)
#         end 
#         set_string_names_on_creation(model, false)

#         @variable(model, P[1:n, 1:n], PSD)
#         if !isnothing(Pi)
#             set_start_value.(P, Pi)  # set initial guess for the quadratic P matrix
#         end

#         if options.assume_nonorthogonal
#             # Custom/calligraphic P matrix (for the Frobenius norm)
#             PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
#             p = vec(P)
#             for j = 1:n
#                 PP[j,n^2*(j-1)+1:n^2*j] .= p
#             end
#             PP = eliminate(PP,3)  # convert to non-redundant

#             @expression(model, inside_norm, sum((2.0*P*Xdot + Q*X - Q*PP*X3).^2))  
#             @objective(model, Min, inside_norm)
#         else
#             p = vec(P)
#             q = vec(Q)
#             qp = Matrix(q ⊗ p)
#             pT = p' * D2  # make it non-redundant and transposed
#             qT = q' * D2  # make it non-redundant and transposed
#             qpT = qp' * D4  # make it non-redundant and transposed

#             @expression(model, inside_norm, sum((pT*XdX_p_XXd + qT*X2 - qpT*X4).^2))  
#             @objective(model, Min, inside_norm)
#         end

#         # Add a constraint to make A positive definite
#         for i in 1:n
#             @constraint(model, P[i, i] >= options.α)
#         end
#     end
    
#     JuMP.optimize!(model)
#     P_sol = value.(P)
#     return P_sol, JuMP.objective_value(model)
# end



function optimize_lyapunov(op::Operators, X::AbstractArray{T}, Q::AbstractArray{T}, 
        options::LyapInfOptions; Pi=nothing) where {T<:Real}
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
            # @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + 2.0*P*E*X3 + Q*X + Qtilde*X3)
        elseif options.is_quad
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + Q*X - Q*PP*X3)
            # @constraint(model, Z .== 2.0*P*A*X + 2.0*P*F*X2 + Q*X + Qtilde*X3)
        elseif options.is_cubic
            @constraint(model, Z .== 2.0*P*A*X + 2.0*P*E*X3 + Q*X - Q*PP*X3)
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


# """
# $(SIGNATURES)

# Compute the column-wise Kronecker product of Xdot and X: Xdot ⊗ X
# """
# function xdot_kron_x(Xdot, X)
#     function vec_col(xdot, x)
#         return xdot ⊗ x
#     end
#     tmp = vec_col.(eachcol(Xdot), eachcol(X))
#     return reduce(hcat, tmp)
# end


# """
# $(SIGNATURES)

# Compute the column-wise Kronecker product of X and Xdot: X ⊗ Xdot
# """
# function x_kron_xdot(Xdot, X)
#     function vec_col(x, xdot)
#         return x ⊗ xdot
#     end
#     tmp = vec_col.(eachcol(X), eachcol(Xdot))
#     return reduce(hcat, tmp)
# end
