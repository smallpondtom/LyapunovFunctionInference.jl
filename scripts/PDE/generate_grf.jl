"""
Example script for generating Gaussian Random Field (GRF) initial conditions.
"""

## --- Packages ----------------------------------------------------------------
using CairoMakie
using LinearAlgebra
using Random

## --- GRF function file -------------------------------------------------------
Random.seed!(1234)  # Set a seed for reproducibility
include("utilities/grf.jl")


## --- Generate GRF initial conditions -----------------------------------------
τ = 1
α = 1
klgrf = KLGRF(τ=τ, α=α, BC="P")
xspan = range(0, 1, length=2^7) |> collect
xdomain = (0.0, 1.0)

## --- Plot initial conditions -------------------------------------------------
fig = Figure(fontsize=20, size=(800,400))
ax = Axis(
    fig[1,1], 
    xlabel=L"x", ylabel=L"u(x,0)", 
    title=L"GRF: $\tau=%$τ, ~\alpha=%$α$"
)
lines = []
labels = []
for n in [1, 5, 10, 20, 50, 100]
    ui = klgrf(xspan, n, xdomain[2], 1e1)
    ln = lines!(ax, xspan, ui)
    push!(lines, ln)
    push!(labels, "N = $n")
end
Legend(fig[1,2], lines, labels)
display(fig)