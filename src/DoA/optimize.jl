"""
$(SIGNATURES)

Convert the quadratic matrix to an affine-linear representation.
"""
function affinelinear_quad(H::AbstractArray{<:Real})
    n = size(H,1)
    Htilde = zeros(n,n,n)
    for i in 1:n
        Htilde[:,:,i] = H[:,(i-1)*n+1:i*n]
    end
    return Htilde
end


"""
$(SIGNATURES)

Convert the cubic matrix to an affine-linear representation.
"""
function affinelinear_cubic(G::AbstractArray{<:Real})
    n = size(G,1)
    Gtilde = zeros(n,n,n,n)
    for i in 1:n, j in 1:n
        Gtilde[:,:,i,j] = G[:,(i-1)*n^2+(j-1)*n+1:(i-1)*n^2+j*n]
    end
    return Gtilde
end


"""
$(SIGNATURES)

Compute the maximum level surface of the quadratic system using convex optimization.
"""
function opt_quad_maxlevelsurface(H::AbstractArray{T}, P::AbstractArray{T}, R::AbstractArray{T};
                                  max_iter, verbose) where {T<:Real}
    # dimension of the dynamics' state
    n = size(H,1)

    # Compute the Cholesky decomposition of the P and R matrices
    Pf = cholesky(P).U
    Rf = cholesky(R).U

    # Compute the affine-linear representation of the quadratic term
    Htilde = affinelinear_quad(H)

    # Define the optimization model
    model = JuMP.Model(SCS.Optimizer)
    JuMP.set_optimizer_attribute(model, "max_iters", max_iter)
    # Set up verbose or silent
    if !verbose
        set_silent(model)
    end 
    set_string_names_on_creation(model, false)

    # Construct the parameterized expression
    d2 = Int(n^2*(n-1)/2)
    JuMP.@variable(model, μ[1:d2])
    Stilde = [SparseMatrixCSC{JuMP.AffExpr,Int64}(undef,n,n) for _ in 1:n]
    ct = 0  # counter
    for i in 1:n, k in i+1:n
        ct += 1 # increment counter
        Stilde[i][:,k] .+= μ[(ct-1)*n+1:ct*n]
        Stilde[k][:,i] .= -Stilde[i][:,k]
    end

    # Construct the parameterized Ψ2 matrix
    Ψ2 = SparseMatrixCSC{JuMP.AffExpr,Int64}(undef,n^2,n)
    for i in 1:n
        Ψ2[(i-1)*n+1:i*n,:] .= (Htilde[:,:,i] + Stilde[i][:,:])' * P + P * (Htilde[:,:,i] + Stilde[i][:,:])
    end

    # Define the objective
    J2 = ((Pf' ⊗ Rf') \ Ψ2) / Rf

    # Define the optimization problem (minimize the spectral norm of J2)
    JuMP.@variable(model, t)
    JuMP.@constraint(model, [t; vec(J2)] in MOI.NormSpectralCone(n^2,n))
    JuMP.@objective(model, Min, t)
    JuMP.optimize!(model)

    # Obtain solution
    αstar = JuMP.objective_value(model)

    # Compute the maximum level surface
    cstar = 1 / αstar^2

    return cstar, αstar
end


"""
$(SIGNATURES)

Compute the maximum level surface of the cubic system using convex optimization.
"""
function opt_cubic_maxlevelsurface(G::AbstractArray{T}, P::AbstractArray{T}, R::AbstractArray{T};
                                  max_iter, verbose) where {T<:Real}
    # dimension of the dynamics' state
    n = size(G,1)

    # Compute the Cholesky decomposition of the P and R matrices
    Pf = cholesky(P).U
    Rf = cholesky(R).U

    # Compute the affine-linear representation of the cubic term
    Gtilde = affinelinear_cubic(G)

    # Define the optimization model
    model = JuMP.Model(SCS.Optimizer)
    JuMP.set_optimizer_attribute(model, "max_iters", max_iter)
    # Set up verbose or silent
    if !verbose
        set_silent(model)
    end 
    set_string_names_on_creation(model, false)

    # Construct the parameterized expression
    d3 = Int(n^2*(n-1)*(n+4)/6)
    JuMP.@variable(model, μ[1:d3])
    Stilde = [SparseMatrixCSC{JuMP.AffExpr,Int64}(undef,n,n) for _ in 1:n, _ in 1:n]
    ct = 0  # counter
    for i in 1:n, j in i:n, k in j:n
        # Assign the elements for all permutations
        permutations = [
            n^2*(i-1) + n*(j-1) + k, # sub2ind([n, n, n], i, j, k)
            n^2*(i-1) + n*(k-1) + j, # sub2ind([n, n, n], i, k, j)
            n^2*(j-1) + n*(i-1) + k, # sub2ind([n, n, n], j, i, k)
            n^2*(j-1) + n*(k-1) + i, # sub2ind([n, n, n], j, k, i)
            n^2*(k-1) + n*(i-1) + j, # sub2ind([n, n, n], k, i, j)
            n^2*(k-1) + n*(j-1) + i  # sub2ind([n, n, n], k, j, i)
        ]

        # For cases where two or all indices are the same, 
        # we should not count permutations more than once.
        unique_permutations = unique(permutations)

        if length(unique_permutations) != 1  # indices of tensor (q,r,p)
            pidx = unique_permutations .÷ n  # quotient
            ridx = unique_permutations .% n  # remainder

            # When remainder is nonzero we must shift the corresponding pidx by 1
            pidx[ridx .!= 0] .+= 1

            # Zero ridx entries should be equal to n 
            ridx[ridx .== 0] .= n

            # Convert the linear indices to subscript indices of nxn
            row, col = divrem.(pidx.-1,n) |> x -> (last.(x) .+ 1, first.(x) .+ 1)

            # Get the length of pidx to figure out how many elements
            # with the same parameter exist. For example, when n = 3,
            # x1^2x2 has 3 columns with the same magnitude
            # (equivalent under sign change). However, there are 6 of
            # x1x2x3.
            D = length(pidx)
            ct += 1  # increment counter
            if D == 3  # divide by two so they cancel each other out
                μ_ = μ[(ct-1)*n+1:ct*n]
                Stilde[row[1],col[1]][:,ridx[1]] .+= μ_
                Stilde[row[2],col[2]][:,ridx[2]] .-= μ_ / 2.0
                Stilde[row[3],col[3]][:,ridx[3]] .-= μ_ / 2.0
            elseif D == 6  # divide by five so they cancel each other out
                μ_ = μ[(ct-1)*n+1:ct*n]
                Stilde[row[1],col[1]][:,ridx[1]] .+= μ_
                Stilde[row[2],col[2]][:,ridx[2]] .-= μ_ / 5.0
                Stilde[row[3],col[3]][:,ridx[3]] .-= μ_ / 5.0
                Stilde[row[4],col[4]][:,ridx[4]] .-= μ_ / 5.0
                Stilde[row[5],col[5]][:,ridx[5]] .-= μ_ / 5.0
                Stilde[row[6],col[6]][:,ridx[6]] .-= μ_ / 5.0
            end
        end
    end

    # Construct the parameterized Ψ3 matrix
    Ψ3 = SparseMatrixCSC{JuMP.AffExpr,Int64}(undef,n^2,n^2)
    for i in 1:n, j in 1:n
        Ψ3[(i-1)*n+1:i*n,(j-1)*n+1:j*n] .= (Gtilde[:,:,i,j] + Stilde[i,j][:,:])' * P + P * (Gtilde[:,:,i,j] + Stilde[i,j][:,:])
    end

    # Define the objective
    J3 = ((Pf' ⊗ Rf') \ Ψ3) / (Pf ⊗ Rf)

    # Define the optimization problem (minimize the max eigenvalue of J3)
    JuMP.@variable(model, t)
    Id = Matrix{Float64}(LinearAlgebra.I, n^2, n^2)
    JuMP.@constraint(model, t .* Id - J3 in JuMP.PSDCone())
    JuMP.@objective(model, Min, t)
    JuMP.optimize!(model)

    # Obtain solution
    βstar = JuMP.objective_value(model)

    # Compute the maximum level surface
    cstar = βstar > 0 ? 1 / βstar : Inf

    return cstar, βstar
end


"""
    opt_maxlevelsurface(op::Operators, P::AbstractArray{<:Real}, dims::Tuple=(1,2);
                        max_iter=1000, verbose=false, symm_tol=1e-15) → cstar

Compute the maximum level surface of the quadratic, cubic, or quadratic-cubic system using 
convex optimization [TesiSD1996](@citet).

# Arguments
- `op::Operators`: The operators of the system.
- `P::AbstractArray{<:Real}`: The solution of the Lyapunov equation.
- `dims::Tuple=(1,2)`: The dimensions of the system. Default is `(1,2)`.
- `max_iter=1000`: The maximum number of iterations. Default is `1000`.
- `verbose=false`: Whether to display the optimization process. Default is `false`.
- `symm_tol=1e-15`: The tolerance for checking the symmetry of the matrix. Default is `1e-15`.

# Output
- `cstar`: The maximum level surface.
"""
function opt_maxlevelsurface(op::Operators, P::AbstractArray{<:Real}, dims::Tuple=(1,2);
                             max_iter=1000, verbose=false, symm_tol=1e-15)
    # Compute the R matrix from the Lyapunov equation
    R = -(op.A' * P + P * op.A)
    if all(isapprox.(R - R', 0; atol=symm_tol))
        R = (R + R') / 2  # ensure R is symmetric if below tolerance
    else
        error("R is not symmetric.")
    end

    # Compute the maximum level surface
    if (2 in dims) && (3 in dims)  # Quadratic-Cubic system
        # Compute quadratic 
        _, αstar = opt_quad_maxlevelsurface(op.A2, P, R; max_iter=max_iter, verbose=verbose)
        # Compute cubic
        _, βstar = opt_cubic_maxlevelsurface(op.A3, P, R; max_iter=max_iter, verbose=verbose)
        # Use both results to compute for quad-cubic case
        tmp = αstar^2 + 4*βstar
        if tmp >= 0
            rstar = (-αstar + sqrt(tmp)) / 2 / βstar  # minimum positive real solution
            cstar = rstar^2
        else
            cstar = Inf
        end 
    elseif (2 in dims) && !(3 in dims)  # Quadratic system
        cstar, _ = opt_quad_maxlevelsurface(op.A2, P, R; max_iter=max_iter, verbose=verbose)
    elseif !(2 in dims) && (3 in dims)  # Cubic system
        cstar, _ = opt_cubic_maxlevelsurface(op.A3, P, R; max_iter=max_iter, verbose=verbose)
    else
        error("Invalid dimensions. Support only for quadratic and cubic systems.")
    end
    return cstar
end