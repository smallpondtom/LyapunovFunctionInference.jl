"""
    Lyapunov Function Inference (LyapInf) Package Module
"""

module LyapunovFunctionInference

using LinearAlgebra
using DocStringExtensions
using JuMP
using Ipopt, SCS
using Parameters

import Distributions: Uniform
import MatrixEquations: lyapc
import Random: rand, rand!, shuffle
import QuasiMonteCarlo
import LiftAndLearn: Operators, lifting
import UniqueKronecker: kron_snapshot_matrix, unique_kron_snapshot_matrix, circulant_kron_snapshot_matrix, dupmat, eliminate
import Kronecker: ⊗
import SparseArrays: SparseMatrixCSC

include("DoA/doa.jl")
include("LyapInf/lyapinf.jl")

end # module LyapunovFunctionInference
