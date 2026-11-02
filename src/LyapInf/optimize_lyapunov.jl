"""
    optimize_lyapunov(X, Xdot, Q, options; Pi=nothing) → P, cost

Optimize the (SOS) Lyapunov function Gram matrix for the black-box LyapInf
method. For a Lyapunov ansatz of even degree `2ν = options.polynomial_order`,
the Lyapunov function is parameterized as

``V(s) = z(s)^⊤ P z(s)``,  ``z(s) = [s; s^{⊘2}; …; s^{⊘ν}] ∈ ℝ^d``,

with `d = sos_basis_dimension(N, ν)` and `P ∈ 𝕊^d`, `P ⪰ αI ≻ 0` (Gram/SOS
representation, thesis Sec. 3.3.3). Setting `polynomial_order = 2` recovers the
quadratic ansatz ``V(s) = s^⊤ P s`` exactly.

The minimized objective is the mean-squared Zubov residual

``R(P, s, ṡ) = p̃^⊤ (ż ⊛^u z) + q̃^⊤ s^{⊘2} - (q̃^⊤ s^{⊘2})(p̃^⊤ z^{⊘2})``,

which is linear in the unique-form parameter vector ``p̃ = D_{d,2}^⊤ vec(P)``
for a fixed auxiliary matrix `Q`.

# Arguments
- `X::AbstractArray{T}`: State trajectory data (N × K)
- `Xdot::AbstractArray{T}`: State trajectory derivative data (N × K)
- `Q::AbstractArray{T}`: Q matrix of the auxiliary function h(s) = s'Qs
- `options::LyapInfOptions`: Options for the optimization
- `Pi`: Initial P matrix for the optimization (d × d, optional)

# Output
- `P::AbstractArray{T}`: Optimized SOS Gram matrix (d × d)
- `cost::Real`: Objective value of the optimization
"""
function optimize_lyapunov(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray{T},
        options::LyapInfOptions; Pi=nothing) where {T<:Real}

    # Housekeeping checks
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

    # Manifold-optimization solvers (log barrier or SPD parametrization), see optimize_lyapunov_manopt.jl
    if options.optimizer in ["manopt", "Manopt"]
        P_m, cost_m, _ = optimize_lyapunov_manopt(X, Xdot, Q, options; Pi=Pi)
        return P_m, cost_m
    end

    # Legacy formulation assuming non-orthogonal residual weighting (quadratic ansatz only)
    if options.assume_nonorthogonal
        @assert options.polynomial_order == 2 "The nonorthogonal formulation only supports the quadratic (degree-2) Lyapunov ansatz."
        return optimize_lyapunov_nonorthogonal(X, Xdot, Q, options; Pi=Pi)
    end

    ν = options.polynomial_order ÷ 2  # SOS basis order (V has degree 2ν)

    # SOS basis snapshot matrices: columns z(x_k) and ż(x_k)
    Z, Zdot = sos_basis_snapshots(X, Xdot, ν)
    d = size(Z, 1)

    # Snapshot data of the Zubov residual (all numeric, computed once):
    #   Z2  = z^{⊘2}                        (unique quadratic monomials of z)
    #   C2  = ż ⊛^u z                       (unique circulant Kronecker product)
    #   h_k = x_k' Q x_k                    (auxiliary function values)
    #   Φ   = C2 - Z2 .* h'                 (residual regressor, m × K)
    Z2 = unique_kron_snapshot_matrix(Z, 2)
    C2 = circulant_kron_snapshot_matrix(Zdot, Z; redundant=false)
    h = vec(sum(X .* (Q * X), dims=1))
    Φ = C2 .- Z2 .* h'
    D2 = dupmat(d, 2)  # duplication matrix relating vec(P) and the unique parameters

    if options.optimizer in ["ipopt", "Ipopt"]
    #=================#
    ###### Ipopt ######
    #=================#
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

        @variable(model, P[1:d, 1:d], Symmetric)
        @variable(model, Ld[1:d, 1:d] >= 0, Symmetric)  # Lower triangular matrix
        L = LinearAlgebra.LowerTriangular(Ld)
        if !isnothing(Pi) && size(Pi, 1) == d
            set_start_value.(P, Pi)  # set initial guess for the Gram matrix
        end

        # Residual: r_k = p̃' Φ[:,k] + h_k, linear in p̃ = D2' vec(P)
        pt = Matrix(D2') * collect(vec(P))
        @variable(model, Z_[1:K])
        @constraint(model, Z_ .== Φ' * pt .+ h)
        @objective(model, Min, sum(Z_ .^ 2) / K)

        # Add constraints for positive definiteness:
        # Cholesky decomposition constraint: P = L * L'
        for i in 1:d
            for j in 1:d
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

        @variable(model, P[1:d, 1:d], Symmetric)
        if !isnothing(Pi) && size(Pi, 1) == d
            set_start_value.(P, Pi)  # set initial guess for the Gram matrix
        end

        # Residual: r_k = p̃' Φ[:,k] + h_k, linear in p̃ = D2' vec(P)
        pt = Matrix(D2') * collect(vec(P))
        @expression(model, res, Φ' * pt .+ h)
        @objective(model, Min, sum(res .^ 2) / K)

        # Strict positive definiteness through the eigenvalue shift: P - αI ⪰ 0
        @constraint(model, LinearAlgebra.Symmetric(P - options.α * Matrix(1.0I, d, d)) in PSDCone())
    end

    JuMP.optimize!(model)
    P_sol = value.(P)
    return P_sol, JuMP.objective_value(model)
end


"""
    optimize_lyapunov_nonorthogonal(X, Xdot, Q, options; Pi=nothing) → P, cost

Legacy formulation of the quadratic LyapInf optimization that keeps the
residual in its matrix (non-vectorized) form. Only supports the quadratic
Lyapunov ansatz.
"""
function optimize_lyapunov_nonorthogonal(X::AbstractArray{T}, Xdot::AbstractArray{T}, Q::AbstractArray{T},
        options::LyapInfOptions; Pi=nothing) where {T<:Real}
    n, K = size(X)
    X3 = unique_kron_snapshot_matrix(X, 3)  # Cubic snapshot matrix (non-redundant)

    if options.optimizer in ["ipopt", "Ipopt"]
        model = Model(Ipopt.Optimizer)
        set_optimizer_attribute(model, "max_iter", options.max_iter)
        if options.ipopt_linear_solver != "none"
            if options.HSL_lib_path != "none"
                set_attribute(model, "hsllib", options.HSL_lib_path)
            end
            set_attribute(model, "linear_solver", options.ipopt_linear_solver)
        end
        if !options.verbose
            set_silent(model)
        end
        set_string_names_on_creation(model, false)

        @variable(model, P[1:n, 1:n], Symmetric)
        @variable(model, Ld[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
        L = LinearAlgebra.LowerTriangular(Ld)
        if !isnothing(Pi)
            set_start_value.(P, Pi)
        end

        # Custom/calligraphic P matrix (for the Frobenius norm)
        PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
        p = vec(P)
        for j = 1:n
            PP[j, n^2*(j-1)+1:n^2*j] .= p
        end
        PP = eliminate(PP, 3)  # convert to non-redundant

        @variable(model, Z[1:n, 1:K])
        @constraint(model, Z .== 2.0 * P * Xdot + Q * X - Q * PP * X3)
        @objective(model, Min, sum(Z .^ 2))

        # Cholesky decomposition constraint: P = L * L'
        for i in 1:n
            for j in 1:n
                @constraint(model, P[i, j] == sum(L[i, k] * L[j, k] for k in 1:min(i, j)))
            end
        end
    else
        model = Model(SCS.Optimizer)
        set_optimizer_attribute(model, "max_iters", options.max_iter)
        if !options.verbose
            set_silent(model)
        end
        set_string_names_on_creation(model, false)

        @variable(model, P[1:n, 1:n], PSD)
        if !isnothing(Pi)
            set_start_value.(P, Pi)
        end

        # Custom/calligraphic P matrix (for the Frobenius norm)
        PP = SparseMatrixCSC{JuMP.VariableRef,Int64}(undef, n, n^3)
        p = vec(P)
        for j = 1:n
            PP[j, n^2*(j-1)+1:n^2*j] .= p
        end
        PP = eliminate(PP, 3)  # convert to non-redundant

        @expression(model, inside_norm, sum((2.0 * P * Xdot + Q * X - Q * PP * X3) .^ 2))
        @objective(model, Min, inside_norm)

        # Add a constraint to make P positive definite
        for i in 1:n
            @constraint(model, P[i, i] >= options.α)
        end
    end

    JuMP.optimize!(model)
    P_sol = value.(P)
    return P_sol, JuMP.objective_value(model)
end
