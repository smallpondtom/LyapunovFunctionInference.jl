export lyapinf

include("options.jl")
include("sos_basis.jl")
include("optimize_lyapunov.jl")
include("optimize_lyapunov_manopt.jl")
include("optimize_auxiliary.jl")
include("optimize_both.jl")

"""
    lyapinf(X, Xdot, options; Pi=nothing, Qi=nothing) → P, Q, cost, ∇cost

Infer the Lyapunov function using the black-box Lyapunov Function Inference
(LyapInf) method with a sum-of-squares (SOS) Lyapunov ansatz of even degree
`options.polynomial_order = 2ν`:

``V(s) = z(s)^⊤ P z(s)``,  ``z(s) = [s; s^{⊘2}; …; s^{⊘ν}] ∈ ℝ^d``,

where `P` is a d × d symmetric positive definite Gram matrix and
`d = sos_basis_dimension(N, ν)`. Setting `polynomial_order = 2` recovers the
quadratic ansatz ``V(s) = s^⊤ P s`` with `d = N`.

# Arguments
- `X::AbstractArray{T}`: State trajectory data (N × K)
- `Xdot::AbstractArray{T}`: State trajectory derivative data (N × K)
- `options::LyapInfOptions`: Options for the optimization
- `Pi`: Initial P matrix for the optimization (d × d, optional)
- `Qi`: Initial Q matrix for the optimization (N × N, optional). For
  `optimize_PandQ = "P"` this matrix is held fixed as the auxiliary function
  matrix, i.e., h(s) = s'Qi*s.

# Output
- `P::AbstractArray{T}`: Optimized SOS Gram matrix (d × d)
- `Q::AbstractArray{T}`: Optimized (or fixed) Q matrix (N × N)
- `cost::Real`: Objective value of the optimization
- `∇cost::Real`: Gradient of the objective value (only for "alternate")
"""
function lyapinf(
    X::AbstractArray{T},  # state trajectory data
    Xdot::AbstractArray{T},  # state trajectory derivative data
    options::LyapInfOptions;   # Options for the optimization
    Pi=nothing,  # Initial P matrix for the optimization
    Qi=nothing   # Initial Q matrix for the optimization
) where {T<:Real}
    # Convergence metrics
    Jzubov_lm1 = 0  # Jzubov(l-1)
    check = 0    # run a few extra iterations to make sure the error is decreasing

    # Dimensions of the state and of the SOS basis
    N = size(X, 1)
    ν = options.polynomial_order ÷ 2
    d = sos_basis_dimension(N, ν)

    # Initialize P and Q
    Q = isnothing(Qi) ? 1.0I(N) : Qi
    P = isnothing(Pi) ? 1.0I(d) : Pi

    if options.optimize_PandQ == "alternate"
        for l in 1:options.opt_max_iter
            # Optimize for the P matrix
            P, Jzubov = optimize_lyapunov(X, Xdot, Q, options; Pi=Pi)
            λ_P = eigvals(P)
            λ_P_real = real.(λ_P)
            Pi = P

            # Optimize for the Q matrix
            Q, _ = optimize_auxiliary(X, Xdot, P, options; Qi=Qi)
            λ_Q = eigvals(Q)
            λ_Q_real = real.(λ_Q)
            Qi = Q

            # Compute some metrics to check the convergence
            diff_P = norm(P - P', 2)
            diff_Q = norm(Q - Q', 2)

            # Compute the gradient of the objective function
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
            state dimension:                     $(N)
            SOS basis dimension:                 $(d)
            Lyapunov function degree:            $(options.polynomial_order)
            α:                                   $(options.α)
            β:                                   $(options.β)
            """

            # Adjust the P and Q if needed for negative eigenvalues
            if all(λ_P_real .> 0) && all(λ_Q_real .> 0)
                # nothing to adjust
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
                @info "Maximum iteration reached. Returning the last result."
                return P, Q, Jzubov, ∇Jzubov
            end
        end
    elseif options.optimize_PandQ == "P"
        # Optimize for the P matrix with fixed Q
        P, Jzubov = optimize_lyapunov(X, Xdot, Q, options; Pi=Pi)
        λ_P = eigvals(P)
        λ_P_real = real.(λ_P)
        diff_P = norm(P - P', 2)

        # Logging
        @info """[LyapInf: Optimize P only]
        Objective value:                     $(Jzubov)
        ||P - P'||_F:                        $(diff_P)
        eigenvalues of P:                    $(round.(λ_P; sigdigits=4))
        # of Real(λp) <= 0:                  $(count(i->(i <= 0), λ_P_real))
        state dimension:                     $(N)
        SOS basis dimension:                 $(d)
        Lyapunov function degree:            $(options.polynomial_order)
        α:                                   $(options.α)
        """
        return P, Q, Jzubov, nothing

    elseif options.optimize_PandQ == "joint"
        # Optimize for the P and Q matrices jointly
        P, Q, Jzubov = optimize_both(X, Xdot, options; Pi=Pi, Qi=Qi)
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
        state dimension:                     $(N)
        α:                                   $(options.α)
        β:                                   $(options.β)
        """
        return P, Q, Jzubov, nothing
    end
end
