"""
    optimize_both(X, Xdot, options; Pi=nothing, Qi=nothing) → P, Q, cost

Optimize both the Lyapunov function matrix `P` and the auxiliary function
matrix `Q` jointly for the black-box LyapInf method (quadratic ansatz only).
The joint problem is nonconvex due to the bilinear term
``(s^⊤ Q s)(s^⊤ P s)`` and is solved with Ipopt.

# Arguments
- `X::AbstractArray{T}`: State trajectory data (N × K)
- `Xdot::AbstractArray{T}`: State trajectory derivative data (N × K)
- `options::LyapInfOptions`: Options for the optimization
- `Pi`: Initial P matrix for the optimization (optional)
- `Qi`: Initial Q matrix for the optimization (optional)

# Output
- `P::AbstractArray{T}`: Optimized P matrix
- `Q::AbstractArray{T}`: Optimized Q matrix
- `cost::Real`: Objective value of the optimization
"""
function optimize_both(X::AbstractArray{T}, Xdot::AbstractArray{T}, options::LyapInfOptions;
        Pi=nothing, Qi=nothing) where {T<:Real}
    n, K = size(X)
    @assert n < K "The number of states must be less than the number of time steps."
    @assert size(Xdot) == size(X) "The state trajectory and its derivative must have the same size."
    @assert options.polynomial_order == 2 "Joint optimization of P and Q only supports the quadratic (degree-2) Lyapunov ansatz."

    # Snapshot data (all numeric, computed once)
    C2 = circulant_kron_snapshot_matrix(Xdot, X; redundant=false)  # ẋ ⊛^u x
    X2 = unique_kron_snapshot_matrix(X, 2)                          # x^{⊘2}
    D2 = dupmat(n, 2)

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
        set_start_value.(P, Pi)
    end

    # Q matrix
    @variable(model, Q[1:n, 1:n], Symmetric)
    @variable(model, Rd[1:n, 1:n] >= 0, Symmetric)  # Lower triangular matrix
    R = LinearAlgebra.LowerTriangular(Rd)
    if !isnothing(Qi)
        set_start_value.(Q, Qi)
    end

    # Residual: r_k = V̇_k + h_k (1 - V_k)
    #   V̇_k = p̃' (ẋ ⊛^u x)_k,  V_k = p̃' x_k^{⊘2},  h_k = q̃' x_k^{⊘2}
    pt = Matrix(D2') * collect(vec(P))
    qt = Matrix(D2') * collect(vec(Q))
    @expression(model, vd[k=1:K], sum(pt[i] * C2[i, k] for i in axes(C2, 1)))
    @expression(model, v[k=1:K], sum(pt[i] * X2[i, k] for i in axes(X2, 1)))
    @expression(model, h[k=1:K], sum(qt[i] * X2[i, k] for i in axes(X2, 1)))
    @variable(model, Z_[1:K])
    @constraint(model, [k = 1:K], Z_[k] == vd[k] + h[k] * (1.0 - v[k]))
    @objective(model, Min, sum(Z_ .^ 2) / K)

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
