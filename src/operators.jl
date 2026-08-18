export Operators, lifting

"""
$(TYPEDEF)

Organize the polynomial operators of the system in a structure. This is a
self-contained replacement for the `Operators` structure previously imported
from LiftAndLearn.jl, so that LyapunovFunctionInference.jl carries no
dependency on that package.

# Fields
- `A`: linear state operator
- `B`: linear input operator
- `C`: linear output operator
- `D`: linear input-output coupling operator
- `A2`: quadratic state operator with redundancy
- `A3`: cubic state operator with redundancy
- `A4`: quartic state operator with redundancy
- `A2u`: quadratic state operator with no redundancy
- `A3u`: cubic state operator with no redundancy
- `A4u`: quartic state operator with no redundancy
- `A2t`: quadratic state operator with redundancy in 3-dim tensor form
- `N`: bilinear (state-input) operator
- `K`: constant operator
- `f`: nonlinear function operator f(x,u)
- `dims`: dimensions of the operators
"""
Base.@kwdef mutable struct Operators
    # Linear IO system operators
    A::Union{AbstractArray{<:Number},Real} = 0                                             # linear
    B::Union{AbstractArray{<:Number},Real} = 0                                             # control
    C::Union{AbstractArray{<:Number},Real} = 0                                             # output
    D::Union{AbstractArray{<:Number},Real} = 0                                             # input-output coupling

    # Polynomial state operators
    A2::Union{AbstractArray{<:Number},Real} = 0                                            # quadratic redundant
    A3::Union{AbstractArray{<:Number},Real} = 0                                            # cubic redundant
    A4::Union{AbstractArray{<:Number},Real} = 0                                            # quartic redundant

    # Polynomial state operators (unique/non-redundant)
    A2u::Union{AbstractArray{<:Number},Real} = 0                                           # quadratic non-redundant
    A3u::Union{AbstractArray{<:Number},Real} = 0                                           # cubic non-redundant
    A4u::Union{AbstractArray{<:Number},Real} = 0                                           # quartic non-redundant

    # Polynomial state operators (tensor/unflattened)
    A2t::Union{AbstractArray{<:Number},Real} = 0                                           # quadratic tensor

    # State-input coupled operators
    N::Union{AbstractArray{<:Number},AbstractArray{<:AbstractArray{<:Number}},Real} = 0    # bilinear

    # Constant operators
    K::Union{AbstractArray{<:Number},Real} = 0                                             # constant

    # Nonlinear function operator f(x,u) built from the defined operators
    f::Function = (x, u) -> A * x +
        (iszero(A2u) ? zero(x) : A2u * ⊘(x, 2)) +
        (iszero(A3u) ? zero(x) : A3u * ⊘(x, 3)) +
        (iszero(A4u) ? zero(x) : A4u * ⊘(x, 4))

    # Concatenated operators from the solution of OpInf
    O::Union{AbstractArray{<:Number},Real} = 0

    # Dimensions
    dims::Dict{Symbol,Int64} = Dict(
        :A => iszero(A) ? 0 : size(A, 1),
        :B => iszero(B) ? 0 : size(B, 2),
        :C => iszero(C) ? 0 : size(C, 1),
        :N => iszero(N) ? 0 : size(A, 1) * size(B, 2),
        :A2 => iszero(A2) ? 0 : size(A2, 2),
        :A3 => iszero(A3) ? 0 : size(A3, 2),
        :A4 => iszero(A4) ? 0 : size(A4, 2),
        :A2u => iszero(A2u) ? 0 : size(A2u, 2),
        :A3u => iszero(A3u) ? 0 : size(A3u, 2),
        :A4u => iszero(A4u) ? 0 : size(A4u, 2),
    )
end


"""
$(TYPEDEF)

Lifting map structure. Self-contained replacement for the `lifting` structure
previously imported from LiftAndLearn.jl.

## Fields
- `N`: number of variables of the original nonlinear dynamics
- `Nl`: number of variables of the lifted system
- `lift_funcs`: array of lifting transformation functions
- `map`: function to map the data to the new mapped states including original states
- `mapNL`: function to map the data to only the additional lifted states
"""
struct lifting
    N::Int64
    Nl::Int64
    lift_funcs::AbstractArray{Function}
    map::Function
    mapNL::Function

    function lifting(N, Nl, lift_funcs)
        if (Nl - N) != length(lift_funcs)
            error("Number of lifting functions does not match given dimension of lifted states")
        end

        lift_map = Vector{Function}(undef, Nl)
        for i in 1:N
            lift_map[i] = x -> x[i]
        end

        i = 0
        for j in (N+1):Nl
            lift_map[j] = lift_funcs[i+=1]
        end

        # Map all the original and the lifted variables
        function map(x::Union{Vector{Vector{T}},Vector{Matrix{T}},
            Vector{SparseVector{T,Int64}},Vector{SparseMatrixCSC{T,Int64}}}) where {T<:Real}
            splat(idx) = lift_map[idx](x)
            return reduce(vcat, splat.(1:Nl))
        end

        function map(x::AbstractArray{T}, gp::Int=1) where {T<:Real}
            xsep = Vector{Matrix{T}}(undef, N)
            for k in 1:N-1
                xsep[k] = x[Int((k-1)*gp+1):Int(k*gp), :]
            end
            xsep[N] = x[Int((N-1)*gp+1):end, :]
            return map(xsep)
        end

        # Map only the nonlinear lifted variables
        function mapNL(x::Union{Vector{Vector{T}},Vector{Matrix{T}},
            Vector{SparseVector{T,Int64}},Vector{SparseMatrixCSC{T,Int64}}}) where {T<:Real}
            splat(idx) = lift_map[idx](x)
            return reduce(vcat, splat.(N+1:Nl))
        end

        function mapNL(x::AbstractArray{T}, gp::Int=1) where {T<:Real}
            xsep = Vector{Matrix{T}}(undef, N)
            for p in 1:N-1
                xsep[p] = x[Int((p-1)*gp+1):Int(p*gp), :]
            end
            xsep[N] = x[Int((N-1)*gp+1):end, :]
            return mapNL(xsep)
        end

        new(N, Nl, lift_funcs, map, mapNL)
    end
end
