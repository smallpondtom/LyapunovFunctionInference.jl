"""
EXPERIMENTAL: probabilistic lower-bound certificate (relaxed ray sampling, see
utilities/ray_certificate.jl) for the Lyapunov functions of the Van der Pol
benchmark.

Nothing is recomputed: the Gram matrices of degrees 2, 4, 6, 8 and the
settings saved by `vanderpol.jl` are read from data/vanderpol/, and the results
go to the new folders data/vanderpol/certificate*/. Deleting this file,
utilities/ray_certificate.jl and those folders removes the experiment.

Run from the repository root, after `vanderpol.jl`:
    julia -t auto --project=scripts scripts/benchmark/vanderpol_certificate.jl
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using Random
const LFI = LyapunovFunctionInference

## Helper functions
include("models.jl")
include(joinpath(@__DIR__, "..", "utilities", "ray_certificate.jl"))

DATADIR = joinpath(@__DIR__, "data", "vanderpol")
OUTDIR = joinpath(DATADIR, "certificate")

## Saved settings and estimates
settings = Dict(String(k) => v for (k, v) in eachrow(readdlm(joinpath(DATADIR, "settings.csv"), ',')))
μ, R, nu = settings["mu"], settings["R"], Int(settings["n_directions"])
summary, header = readdlm(joinpath(DATADIR, "summary.csv"), ','; header=true)
col(name) = summary[:, findfirst(==(name), vec(header))]

## The system in the scaled coordinates x/R: the operator of degree m is multiplied by R^(m-1)
dynamics = LFI.PolynomialDynamics([R^(m - 1) .* op for (m, op) in enumerate(vanderpol_operators(μ))])

cases = [(label="vanderpol", n=2, degree=Int(d), P=readdlm(joinpath(DATADIR, "gram_degree$(Int(d)).csv"), ','), D=dynamics, level=c)
         for (d, c) in zip(col("degree"), col("cstar"))]

## Certificates with the number of directions of the paper's estimate
run_certificates(cases, OUTDIR; n_directions=nu)

## Variant with the quadratic terms bounded exactly (not in the draft; see utilities/ray_certificate.jl)
run_certificates(cases, OUTDIR * "_exact_quadratic"; n_directions=nu, exact_quadratic=true)
