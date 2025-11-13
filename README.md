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
Clone this repository and try the examples in `scripts` folder.
```
> julia --project="./scripts" scripts/ODE/2D_quad.jl
```

<!-- ### Citing this work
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
  doi = {},
  urldate = {2026-03-30},
  isbn = {},
  langid = {english}
}
``` -->