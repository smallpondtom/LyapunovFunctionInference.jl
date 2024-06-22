include("skp_levelsurface.jl")
include("sampling.jl")
include("optimize.jl")

export soa

"""
    soa(P::AbstractArray{T}) where T

Compute the domain of attraction using inferred quadratic Lyapunov function 
matrix P.

# Arguments
* `P::AbstractArray{T}`: quadratic Lyapunov function matrix

# Returns
* `rmin::Float64`: minimum radius of the domain of attraction
* `rmax::Float64`: maximum radius of the domain of attraction
"""
function soa(P::AbstractArray{T}) where T
    λmin = (abs ∘ eigmin)(P) 
    λmax = (abs ∘ eigmax)(P)
    rmax = 1 / sqrt(λmin)
    rmin = 1 / sqrt(λmax)
    return rmin, rmax
end