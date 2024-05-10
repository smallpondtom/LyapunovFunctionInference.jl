"""
    Lyapunov Function Inference (LyapInf) Package Module
"""

module LyapunovFunctionInference

using LinearAlgebra
using DocStringExtensions
using JuMP
using Ipopt, SCS, NLopt
using Parameters
using Enzyme

import Distributions: Uniform
import MatrixEquations: lyapc
import Random: rand, rand!, shuffle
import QuasiMonteCarlo
import LiftAndLearn: operators, lifting, squareMatStates, cubeMatStates, G2E
import Kronecker: ⊗
import SparseArrays: SparseMatrixCSC

include("doa.jl")
include("intrusive.jl")
include("nonintrusive.jl")

end # module LyapunovFunctionInference
