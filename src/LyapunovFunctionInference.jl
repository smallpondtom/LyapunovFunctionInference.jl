"""
    Lyapunov Function Inference (LyapInf) Package Module
"""

module LyapunovFunctionInference

using LinearAlgebra
using DocStringExtensions
using JuMP, Convex
using Ipopt, SCS, NLopt
using Parameters
using Enzyme

import Distributions: Uniform
import MatrixEquations: lyapc
import Random: rand, rand!, shuffle
import QuasiMonteCarlo
import LiftAndLearn: Operators, lifting, squareMatStates, cubeMatStates, G2E
import Kronecker: ⊗
import SparseArrays: SparseMatrixCSC

include("SoA/soa.jl")
include("LyapInf/intrusive.jl")
include("LyapInf/nonintrusive.jl")

end # module LyapunovFunctionInference
