# LyapunovFunctionInference.jl

<div align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.png">
        <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/logo-light.png">
        <img alt="logo" src="docs/src/assets/logo.png" width="450" height="150">
    </picture>
</div>

### Lyapunov function Inference (LyapInf)
Lyapunov function Inference (LyapInf) is a scientific machine learning method in which propose a quadratic form for the unknown Lyapunov function and fit the unknown quadratic operator to system trajectory data by minimizing the average residual of the Zubov equation, a first-order partial differential equation whose solution yields a Lyapunov function.  Julia implementation of the LyapInf method.

### Installation
Add this repo directly from REPL
```julia-repl
(@v1.10) pkg> add https://github.com/smallpondtom/LyapunovFunctionInference.jl
```

### Get Started
The examples in the `scripts` folder need Julia 1.11 or later. Their environment expects two other packages in folders next to this repository:
```
> git clone https://github.com/smallpondtom/LyapunovFunctionInference.jl
> git clone https://github.com/smallpondtom/UniqueKronecker.jl
> git clone https://github.com/smallpondtom/PoMoReDa PolynomialModelReductionDataset.jl
> cd LyapunovFunctionInference.jl
```
Delete the two `HSL_jll` lines in `scripts/Project.toml` unless you have a local copy of this licensed library. The paper experiments do not use it. Then install the dependencies and try an example, such as the Van der Pol oscillator:
```
> julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
> julia --project=scripts scripts/benchmark/vanderpol.jl
```

### Reproducing the paper
After the setup above, run all experiments of the paper (Van der Pol oscillator, two-machine power system, Nagumo equation, and Swift-Hohenberg equation) from the root directory with
```
> julia run_paper_experiments.jl
```
or only some of them by name (`vanderpol`, `twomachine`, `nagumo`, `swifthohenberg`):
```
> julia run_paper_experiments.jl vanderpol twomachine
```
The results are written to the `data` and `plots` folders inside `scripts/benchmark`, `scripts/nagumo`, and `scripts/swifthohenberg`, and overwrite those of earlier runs. The full run takes several hours, most of it for the Swift-Hohenberg equation.

### Citing this work
If you have used this method or code for your research, we would be grateful if you could cite us using the following BibTex:

```
@inproceedings{koike2026Physics,
  title = {Physics-Informed Machine Learning for Characterizing System Stability},
  booktitle = {{{AIAA SCITECH}} 2026 {{Forum}}},
  author = {Koike, Tomoki and Qian, Elizabeth},
  year = {2026},
  month = jan,
  publisher = {{American Institute of Aeronautics and Astronautics}},
  address = {Orlando, FL},
  doi = {10.2514/6.2026-1617},
  langid = {english}
}
```

and 

```
@misc{koike2026Physics,
  title = {Physics-Informed Machine Learning to Characterize Stability of Reduced-Order Models with Lyapunov Function Inference},
  author = {Koike, Tomoki},
  year = {2026},
  month = Dec,
  number = {arXiv:2612.XXXXX},
  eprint = {2612.XXXXX},
  primaryclass = {math.NA},
  publisher = {arXiv},
  doi = {10.XXXXX/arXiv.2612.XXXXX},
  archiveprefix = {arXiv},
}
```