export sos_basis_dimension, sos_basis_order, sos_basis_vector, sos_basis_vector_derivative, sos_basis_snapshots, sos_lyapunov_functions

"""
    sos_basis_dimension(N::Int, ν::Int) → d

Dimension `d` of the SOS monomial basis vector ``z(s) = [s; s^{⊘2}; …; s^{⊘ν}]``
for a state of dimension `N`, i.e., ``d = \\binom{N+ν}{ν} - 1``. The associated
SOS Lyapunov function ``V(s) = z(s)^⊤ P z(s)`` is a polynomial of degree `2ν`.
"""
sos_basis_dimension(N::Int, ν::Int) = binomial(N + ν, ν) - 1


"""
    sos_basis_order(N::Int, d::Int) → ν

Recover the SOS basis order `ν` (i.e., the maximum monomial degree stacked in
``z(s)``) from the dimension `d` of the Gram matrix `P` and the state dimension
`N`. This is the inverse of [`sos_basis_dimension`](@ref).
"""
function sos_basis_order(N::Int, d::Int)
    ν = 1
    while sos_basis_dimension(N, ν) < d
        ν += 1
    end
    @assert sos_basis_dimension(N, ν) == d "The Gram matrix dimension d=$(d) is not a valid SOS basis dimension for state dimension N=$(N)."
    return ν
end


"""
    sos_basis_vector(x::AbstractVector, ν::Int) → z

Evaluate the SOS monomial basis vector ``z(x) = [x; x^{⊘2}; …; x^{⊘ν}]`` at a
single state `x`, where ``x^{⊘i}`` denotes the unique (non-redundant) Kronecker
power.
"""
function sos_basis_vector(x::AbstractVector, ν::Int)
    ν == 1 && return x
    return reduce(vcat, [⊘(x, i) for i in 1:ν])
end


"""
    sos_basis_vector_derivative(x, xdot, ν; Es=nothing) → ż

Evaluate the time derivative of the SOS monomial basis vector at a single state
`x` with state time derivative `xdot`. Block `i` is the unique-form circulant
Kronecker product ``E_{N,i}(ẋ ⊛ x ⊛ ⋯ ⊛ x)`` implementing the product rule
``d/dt\\, x^{⊘i} = ẋ ⊛^u x ⊛^u ⋯ ⊛^u x`` (thesis Eq. (3.35)).

Optionally pass `Es`, a vector of precomputed elimination matrices
`[elimat(N,2), …, elimat(N,ν)]`, to avoid recomputing them at every call.
"""
function sos_basis_vector_derivative(x::AbstractVector, xdot::AbstractVector, ν::Int; Es=nothing)
    ν == 1 && return xdot
    N = length(x)
    blocks = Vector{Vector{promote_type(eltype(x), eltype(xdot))}}(undef, ν)
    blocks[1] = xdot
    for i in 2:ν
        E = isnothing(Es) ? elimat(N, i) : Es[i-1]
        blocks[i] = E * vec(circulant_kronecker(xdot, ntuple(_ -> x, i - 1)...))
    end
    return reduce(vcat, blocks)
end


"""
    sos_basis_snapshots(X, Xdot, ν) → Z, Zdot

Build the SOS basis snapshot matrices from state data `X` and state derivative
data `Xdot` (both of size N × K). Column `k` of `Z` is ``z(x_k)`` and column
`k` of `Zdot` is ``ż(x_k)``, both of dimension `d = sos_basis_dimension(N, ν)`.
"""
function sos_basis_snapshots(X::AbstractArray{T}, Xdot::AbstractArray{T}, ν::Int) where {T<:Real}
    @assert size(X) == size(Xdot) "The state trajectory and its derivative must have the same size."
    ν == 1 && return Matrix(X), Matrix(Xdot)
    Zblocks = AbstractMatrix{<:Real}[X]
    Zdotblocks = AbstractMatrix{<:Real}[Xdot]
    for i in 2:ν
        push!(Zblocks, unique_kron_snapshot_matrix(X, i))
        push!(Zdotblocks, circulant_kron_snapshot_matrix(Xdot, ntuple(_ -> X, i - 1)...; redundant=false))
    end
    return reduce(vcat, Zblocks), reduce(vcat, Zdotblocks)
end


"""
    sos_lyapunov_functions(P, N; f=nothing) → V, Vdot

Construct callable Lyapunov function ``V(x) = z(x)^⊤ P z(x)`` and its time
derivative from an inferred SOS Gram matrix `P` (of size d × d) for a state of
dimension `N`. The basis order ν is recovered automatically from `d`.

# Arguments
- `P::AbstractMatrix`: inferred SOS Gram matrix
- `N::Int`: dimension of the system state
- `f::Union{Function,Nothing}`: (keyword) the system dynamics ``ẋ = f(x)``. If
  provided, the returned `Vdot` is a single-argument closure
  `Vdot(x) = 2 ż(x)^⊤ P z(x)` with `ż` computed from `f(x)`. If omitted, the
  returned `Vdot` is a two-argument closure `Vdot(x, xdot)` for use with
  trajectory data (fully black-box).

# Output
- `V::Function`: Lyapunov function
- `Vdot::Function`: time derivative of the Lyapunov function
"""
function sos_lyapunov_functions(P::AbstractMatrix{T}, N::Int; f::Union{Function,Nothing}=nothing) where {T<:Real}
    d = size(P, 1)
    @assert size(P, 2) == d "P must be square."
    ν = sos_basis_order(N, d)
    Es = [elimat(N, i) for i in 2:ν]

    V = x -> begin
        z = sos_basis_vector(x, ν)
        return dot(z, P, z)
    end

    Vdot = if isnothing(f)
        (x, xdot) -> begin
            z = sos_basis_vector(x, ν)
            zdot = sos_basis_vector_derivative(x, xdot, ν; Es=Es)
            return 2.0 * dot(zdot, P, z)
        end
    else
        x -> begin
            z = sos_basis_vector(x, ν)
            zdot = sos_basis_vector_derivative(x, f(x), ν; Es=Es)
            return 2.0 * dot(zdot, P, z)
        end
    end

    return V, Vdot
end
