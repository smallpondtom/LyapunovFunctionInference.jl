export opt_maxlevelsurface


function affinelinear_quad(H::AbstractArray{<:Real})
    n = size(H,1)
    Htilde = zeros(n,n,n)
    for i in 1:n
        Htilde[:,:,i] = H[:,(i-1)*n+1:i*n]
    end
    return Htilde
end

function affinelinear_cubic(G::AbstractArray{<:Real})
    n = size(G,1)
    Gtilde = zeros(n,n,n,n)
    for i in 1:n, j in 1:n
        Gtilde[:,:,i,j] = G[:,(i-1)*n^2+(j-1)*n+1:(i-1)*n^2+j*n]
    end
    return Gtilde
end

function opt_quad_maxlevelsurface(H::AbstractArray{T}, P::AbstractArray{T}, R::AbstractArray{T};
                                  max_iter, verbose) where T<:Real  
    # dimension of the dynamics' state
    n = size(H,1)

    # Compute the Cholesky decomposition of the P and R matrices
    Pf = cholesky(P).L
    Rf = cholesky(R).L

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
    J2 = ((Pf ⊗ Rf) \ Ψ2) / Rf'

    # Define the optimization problem
    JuMP.@variable(model, t)
    JuMP.@constraint(model, [t; vec(J2)] in MOI.NormSpectralCone(n^2,n))
    JuMP.@objective(model, Min, t)
    JuMP.optimize!(model)

    # Obtain solution
    αstar = JuMP.value(t)

    # Compute the maximum level surface
    cstar = 1 / αstar^2

    return cstar
end


function opt_maxlevelsurface(op::Operators, P::AbstractArray{<:Real}, dims::Tuple=(1,2);
                             max_iter=1000, verbose=false)
    # Compute the R matrix from the Lyapunov equation
    R = -(op.A' * P + P * op.A)
    if (2 in dims) && (3 in dims)  # Quadratic-Cubic system

    elseif (2 in dims) && !(3 in dims)  # Quadratic system
        # Compute the maximum level surface
        cstar = opt_quad_maxlevelsurface(op.H, P, R; max_iter=max_iter, verbose=verbose)
    elseif !(2 in dims) && (3 in dims)  # Cubic system

    else
        error("Invalid dimensions. Support only for quadratic and cubic systems.")
    end
    return cstar
end