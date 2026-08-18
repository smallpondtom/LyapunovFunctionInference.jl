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
import UniqueKronecker: unique_kronecker, ⊘, circulant_kronecker, ⊛, kron_snapshot_matrix, unique_kron_snapshot_matrix, circulant_kron_snapshot_matrix, dupmat, elimat, symmtzrmat, eliminate
import Kronecker: ⊗
import SparseArrays: SparseMatrixCSC, SparseVector

include("operators.jl")
include("DoA/doa.jl")
include("LyapInf/lyapinf.jl")

end # module LyapunovFunctionInference
