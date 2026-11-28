"""
EXPERIMENTAL: probabilistic lower-bound certificate (relaxed ray sampling, see
utilities/ray_certificate.jl) for the Lyapunov functions of the OpInf reduced
models of the Swift-Hohenberg equation (SH23).

Nothing is recomputed: the selected Gram matrices gram_r<r>_degree<d>.csv, the
ROM operators rom_r<r>_*.csv and the settings saved by `opinf_rom.jl` and
`lyapinf_rom.jl` are read from data/, and the results go to the new folders
data/certificate*/. Deleting this file, utilities/ray_certificate.jl and those
folders removes the experiment.

Run from the repository root, after `lyapinf_rom.jl`:
    julia -t auto --project=scripts scripts/swifthohenberg/rom_certificate.jl [r ...]
"""

## Packages
using DelimitedFiles
using LinearAlgebra
using LyapunovFunctionInference
using Random
const LFI = LyapunovFunctionInference

## Helper functions
include(joinpath(@__DIR__, "..", "utilities", "ray_certificate.jl"))

DATADIR = joinpath(@__DIR__, "data")
OUTDIR = joinpath(DATADIR, "certificate")

## Saved settings and estimates
settings = Dict(String(k) => v for (k, v) in eachrow(readdlm(joinpath(DATADIR, "settings.csv"), ',')))
R, nu = settings["R"], Int(settings["n_directions"])
summary, header = readdlm(joinpath(DATADIR, "summary.csv"), ','; header=true)
col(name) = summary[:, findfirst(==(name), vec(header))]
RS = isempty(ARGS) ? unique(Int.(col("r"))) : parse.(Int, ARGS)

"The ROM of dimension r in the scaled coordinates q/R: the operator of degree m is multiplied by R^(m-1)."
function scaled_rom(r)
    read(name) = Matrix{Float64}(readdlm(joinpath(DATADIR, "rom_r$(r)_$(name).csv"), ','))
    return LFI.PolynomialDynamics([R^(m - 1) .* read(name) for (m, name) in enumerate(("A", "A2u", "A3u"))])
end

## The level saved in summary.csv is c* = min(ĉ, cap); ĉ is recomputed on the directions of the certificate (h = 0)
cases = [(label="sh23_r$(Int(r))", n=Int(r), degree=Int(d), P=readdlm(joinpath(DATADIR, "gram_r$(Int(r))_degree$(Int(d)).csv"), ','),
          D=scaled_rom(Int(r)), level=c)
         for (r, d, c) in zip(col("r"), col("degree"), col("cstar")) if Int(r) in RS]

## Certificates with the number of directions of the paper's estimate
run_certificates(cases, OUTDIR; n_directions=nu)

## Variant with the quadratic terms bounded exactly (not in the draft; see utilities/ray_certificate.jl)
run_certificates(cases, OUTDIR * "_exact_quadratic"; n_directions=nu, exact_quadratic=true)
