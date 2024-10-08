export lyapinf

include("options.jl")
include("optimize_lyapunov.jl")
include("optimize_auxiliary.jl")
include("optimize_both.jl")

"""
    lyapinf(X, Xdot, options; Pi=nothing, Qi=nothing) → P, Q, cost, ∇cost

Infer the Lyapunov function using the black-box Lyapunov Function Inference method.

# Arguments
- `X::AbstractArray{T}`: State trajectory data
- `Xdot::AbstractArray{T}`: State trajectory derivative data
- `options::LyapInfOptions`: Options for the optimization
- `Pi::AbstractArray{T}`: Initial P matrix for the optimization
- `Qi::AbstractArray{T}`: Initial Q matrix for the optimization

# Output
- `P::AbstractArray{T}`: Optimized P matrix
- `Q::AbstractArray{T}`: Optimized Q matrix
- `cost::Real`: Objective value of the optimization
- `∇cost::Real`: Gradient of the objective value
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
        P, Jzubov = optimize_lyapunov(X, Xdot, Q, options; Pi=Pi)

        if options.polynomial_order == 2
            λ_P = eigvals(P)
            diff_P = norm(P - P', 2)
        else 
            λ_P = eigvals(P[1])
            diff_P = norm(P[1] - P[1]', 2)
        end
        λ_P_real = real.(λ_P) 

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
        dimension:                           $(N)
        α:                                   $(options.α)
        β:                                   $(options.β)
        """
        return P, Q, Jzubov, nothing
    end
end



function lyapinf(
    op::Operators,  # Linear and Quadratic operators
    X::AbstractArray{T},  # state trajectory data
    options::LyapInfOptions;   # Options for the optimization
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
            P, Jzubov = optimize_lyapunov(op, X, Q, options; Pi=Pi)
            λ_P = eigvals(P)
            λ_P_real = real.(λ_P) 
            Pi = P 

            # Optimize for the Q matrix
            Q, _ = optimize_auxiliary(op, X, P, options; Qi=Qi)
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
        P, Jzubov = optimize_lyapunov(op, X, Q, options; Pi=Pi)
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
        P, Q, Jzubov = optimize_both(op, X, options; Pi=Pi, Qi=Qi)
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