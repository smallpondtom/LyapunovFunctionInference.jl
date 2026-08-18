"""
    optimize_auxiliary(X, Xdot, P, options; Qi=nothing) → Q, cost

Optimize the auxiliary function matrix `Q` (with h(s) = s'Qs) for the
black-box LyapInf method, given a fixed (SOS) Lyapunov Gram matrix `P`.

For a fixed `P`, the Zubov residual

``R = V̇(s) + h(s)\\,(1 - V(s))``

is linear in the unique-form parameter vector ``q̃ = D_{N,2}^⊤ vec(Q)``, since
``h(s) = q̃^⊤ s^{⊘2}``. The values ``V(s_k) = z_k^⊤ P z_k`` and
``V̇(s_k) = 2 ż_k^⊤ P z_k`` are computed from the data and the given `P`,
where the SOS basis order is recovered automatically from the dimension of `P`.

# Arguments
- `X::AbstractArray{T}`: State trajectory data (N × K)
- `Xdot::AbstractArray{T}`: State trajectory derivative data (N × K)
- `P::AbstractArray{T}`: SOS Gram matrix of the Lyapunov function (d × d)
- `options::LyapInfOptions`: Options for the optimization
- `Qi`: Initial Q matrix for the optimization (optional)

# Output
- `Q::AbstractArray{T}`: Optimized Q matrix (N × N)
- `cost::Real`: Objective value of the optimization
"""
function optimize_auxiliary(X::AbstractArray{T}, Xdot::AbstractArray{T}, P::AbstractArray{T},
        options::LyapInfOptions; Qi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."

    # Recover the SOS basis order from the dimension of P and evaluate V, V̇
    d = size(P, 1)
    ν = sos_basis_order(n, d)
    Z, Zdot = sos_basis_snapshots(X, Xdot, ν)
    v = vec(sum(Z .* (P * Z), dims=1))            # V(x_k) = z_k' P z_k
    vdot = 2.0 .* vec(sum(Zdot .* (P * Z), dims=1))  # V̇(x_k) = 2 ż_k' P z_k

    # Unique quadratic monomials of the state and the duplication matrix
    X2 = unique_kron_snapshot_matrix(X, 2)
    D2 = dupmat(n, 2)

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

        @variable(model, Q[1:n, 1:n], Symmetric)
        @variable(model, Rd[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
        R = LinearAlgebra.LowerTriangular(Rd)
        if !isnothing(Qi)
            set_start_value.(Q, Qi)  # set initial guess for the Q matrix
        end

        # Residual: r_k = V̇_k + (q̃' x_k^{⊘2})(1 - V_k), linear in q̃ = D2' vec(Q)
        qt = Matrix(D2') * collect(vec(Q))
        @variable(model, Z_[1:K])
        @constraint(model, Z_ .== vdot .+ (X2' * qt) .* (1.0 .- v))
        @objective(model, Min, sum(Z_ .^ 2) / K)

        # Add constraints for positive definiteness:
        # Cholesky decomposition constraint: Q = R * R'
        for i in 1:n
            for j in 1:n
                @constraint(model, Q[i, j] == sum(R[i, k] * R[j, k] for k in 1:min(i, j)))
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

        @variable(model, Q[1:n, 1:n], Symmetric)
        if !isnothing(Qi)
            set_start_value.(Q, Qi)  # set initial guess for the Q matrix
        end

        # Residual: r_k = V̇_k + (q̃' x_k^{⊘2})(1 - V_k), linear in q̃ = D2' vec(Q)
        qt = Matrix(D2') * collect(vec(Q))
        @expression(model, res, vdot .+ (X2' * qt) .* (1.0 .- v))
        @objective(model, Min, sum(res .^ 2) / K)

        # Strict positive definiteness through the eigenvalue shift: Q - βI ⪰ 0
        @constraint(model, LinearAlgebra.Symmetric(Q - options.β * Matrix(1.0I, n, n)) in PSDCone())
    end

    JuMP.optimize!(model)
    Q_sol = value.(Q)
    return Q_sol, JuMP.objective_value(model)
end
