"""
Runs every experiment of the paper, in order:

    vanderpol        Van der Pol oscillator           Table 1, benchmark figure
    twomachine       two-machine power system         Table 1, benchmark figure
    nagumo           OpInf ROMs of Nagumo             spectral decay, cross-sections, thresholds, sample size table
    swifthohenberg   OpInf ROMs of Swift-Hohenberg    spectral decay, cross-sections, thresholds, sample size table

Each script runs in its own Julia process with the environment in scripts/,
and the run stops at the first script that fails. The results are written to
data/ and plots/ next to the scripts, OVERWRITING those of earlier runs.

Run from anywhere, for all experiments or only the named ones:
    julia run_paper_experiments.jl [vanderpol] [twomachine] [nagumo] [swifthohenberg]
"""

const SCRIPTS = joinpath(@__DIR__, "scripts")

# Scripts of each experiment in the order of their dependencies
const EXPERIMENTS = [
    "vanderpol" => ["benchmark/vanderpol.jl"],
    "twomachine" => ["benchmark/twomachine.jl"],
    "nagumo" => [
        "nagumo/opinf_rom.jl",                    # FOM data, POD basis, OpInf ROMs, spectral decay figure
        "nagumo/lyapinf_rom.jl",                  # LyapInf, references, SKP estimate (skp_reference.jl) and figures (plot_lyapinf_rom.jl)
        "nagumo/data_quantity_check.jl",          # sample size table
    ],
    "swifthohenberg" => [
        "swifthohenberg/opinf_rom.jl",            # FOM data, POD basis, OpInf ROMs
        "swifthohenberg/plot_opinf_rom.jl",       # spectral decay figure of the paper (r ≤ 7; opinf_rom.jl draws all r)
        "swifthohenberg/lyapinf_rom.jl",          # LyapInf, references and SKP estimate (skp_reference.jl)
        "swifthohenberg/plot_lyapinf_rom.jl",     # figures, which lyapinf_rom.jl does not draw here
        "swifthohenberg/data_quantity_check.jl",  # sample size table, at the (ρ, γ) selected by lyapinf_rom.jl
    ],
]

function main(names)
    known = first.(EXPERIMENTS)
    unknown = setdiff(names, known)
    isempty(unknown) || error("unknown experiment(s) $(join(unknown, ", ")); choose from $(join(known, ", "))")

    selected = isempty(names) ? EXPERIMENTS : filter(e -> first(e) in names, EXPERIMENTS)
    scripts = reduce(vcat, last.(selected))
    for (k, script) in enumerate(scripts)
        @info "[$k/$(length(scripts))] $script"
        t = @elapsed run(`$(Base.julia_cmd()) --project=$SCRIPTS $(joinpath(SCRIPTS, script))`)
        @info "[$k/$(length(scripts))] $script finished in $(round(t / 60, digits=1)) min"
    end
end

main(ARGS)
