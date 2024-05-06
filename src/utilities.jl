"""
    makeCubicOp(n::Int, inds::AbstractArray{Tuple{Int,Int,Int,Int}}, vals::AbstractArray{Real}, 
    which_cubic_term::Union{String,Char}="G") → G or E

Helper function to construct the cubic operator from the indices and values. The indices must
be a 1-dimensional array of tuples of the form `(i,j,k,l)` where `i,j,k,l` are the indices of the
cubic term. For example, for the cubic term ``2.5x_1x_2x_3`` for ``\\dot{x}_4`` would have an
index of `(1,2,3,4)` with a value of `2.5`. The `which_cubic_term` argument specifies which cubic
term to construct (the redundant or non-redundant operator). Note that the values must be a 
1-dimensional array of the same length as the indices.

## Arguments
- `n::Int`: dimension of the cubic operator
- `which_cubic_term::Union{String,Char}="G"`: which cubic term to construct "G" or "E"

## Returns
- the identity cubic operator
"""
function makeIdentityCubicOp(n::Int; which_cubic_term::Union{String,Char}="G")

    # Create the index and value tuples
    inds = []
    vals = []
    for i in 1:n
        # Cubic term
        push!(inds, (i,i,i,i))  
        push!(vals, 1.0)

        for j in 1:n
            if i != j
                # Quadratic term times linear term
                push!(inds, (j,j,i,i))
                push!(vals, 0.5)
            end
        end
    end

    S = zeros(n, n, n, n)
    for (ind,val) in zip(inds, vals)
        i, j, k, l = ind
        if i == j == k
            S[ind...] = val
        elseif (i == j) && (j != k)
            S[i,j,k,l] = val/3
            S[i,k,j,l] = val/3
            S[k,i,j,l] = val/3
        elseif (i != j) && (j == k)
            S[i,j,k,l] = val/3
            S[j,i,k,l] = val/3
            S[j,k,i,l] = val/3
        elseif (i == k) && (j != k)
            S[i,j,k,l] = val/3
            S[j,i,k,l] = val/3
            S[i,k,j,l] = val/3
        else
            S[i,j,k,l] = val/6
            S[i,k,j,l] = val/6
            S[j,i,k,l] = val/6
            S[j,k,i,l] = val/6
            S[k,i,j,l] = val/6
            S[k,j,i,l] = val/6
        end
    end

    G = zeros(n, n^3)
    for i in 1:n
        G[i, :] = vec(S[:, :, :, i])
    end

    if which_cubic_term == "G" || which_cubic_term == 'G'
        return G
    elseif which_cubic_term == "E" || which_cubic_term == 'E'
        return G2E(G)
    else
        error("The cubic term must be either G or E.")
    end
end