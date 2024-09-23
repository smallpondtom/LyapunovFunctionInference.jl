import Parameters: @with_kw
import DifferentialEquations: solve, ODEProblem, RK4, Tsit5
import Random: rand, rand!, seed!

@with_kw mutable struct DataSetting
    N::Int
    num_ic::Int
    ti::Real
    tf::Real
    dt::Real
    DS::Real
    x0_bnds::Tuple{<:Real, <:Real}
    model_type::String
    ICs::Union{Nothing, AbstractArray{<:AbstractArray{<:Real}}, AbstractArray{<:Real}}=nothing
    filter_tol::Real=1e6
    keep_unstable::Bool=false
    approx_derivative::Bool=false
end

# Integrate the model
function integrate_model(ops::Union{AbstractArray{<:AbstractArray{<:Real}},Function,AbstractArray{<:Real}}, 
                         x0::Union{Real,Array{<:Real}}, ti::Real, tf::Real, dt::Real, type::String, dim::Int; 
                         approx_derivative::Bool=false)
    if type == "Q"
        prob = ODEProblem(lin_quad_model!, x0, (ti, tf), ops)
    elseif type == "C"
        prob = ODEProblem(lin_cubic_model!, x0, (ti, tf), ops)
    elseif type == "QC"
        prob = ODEProblem(lin_quad_cubic_model!, x0, (ti, tf), ops)
    elseif type == "N"
        prob = ODEProblem(nonlinear_model!, x0, (ti, tf), ops)
    else
        error("Invalid type")
    end

    sol = solve(prob, RK4(); dt=dt, adaptive=false)
    data = sol[1:dim,:]

    if approx_derivative
        ddata = data[:,2:end] - data[:,1:end-1]
        data = data[:,1:end-1]
    else
        ddata = sol(ti:dt:tf, Val{1})[1:dim,:]
    end

    # if dim == 2
    #     sol = solve(prob, RK4(); dt=dt, adaptive=false)
    #     data = sol[1:2,:]

    #     if approx_derivative
    #         ddata = data[:,2:end] - data[:,1:end-1]
    #         data = data[:,1:end-1]
    #     else
    #         ddata = sol(ti:dt:tf, Val{1})[1:2,:]
    #     end
    # elseif dim == 3
    #     sol = solve(prob, RK4(); dt=dt, adaptive=false)
    #     data = sol[1:3,:]
    #     ddata = sol(ti:dt:tf, Val{1})[1:3,:]
    # else
    #     error("Invalid dimension")
    # end

    return data, ddata, Symbol(sol.retcode)
end


function generate_data(datasetting::DataSetting, ops::Union{LnL.Operators, Function}; seed=1)
    X = []
    Xdot = []
    lb, ub = datasetting.x0_bnds
    ct = 0

    # random seed
    seed!(seed)

    while ct < datasetting.num_ic
        if isnothing(datasetting.ICs)  # Generate random ICs
            if datasetting.N == 1
                x0 = [(ub - lb)*rand() .+ lb]
            else
                x0 = (ub - lb)*rand(datasetting.N) .+ lb
            end
        else  # Use the provided ICs
            if datasetting.N == 1
                x0 = [datasetting.ICs[ct+1]]
            else
                x0 = datasetting.ICs[ct+1]
            end
        end

        if datasetting.model_type == "Q"
            model_params = [ops.A, ops.A2u]
        elseif datasetting.model_type == "C"
            model_params = [ops.A, ops.A3u]
        elseif datasetting.model_type == "QC"
            model_params = [ops.A, ops.A2u, ops.A3u]
        elseif datasetting.model_type == "N"
            model_params = ops
        else
            error("Invalid model type")
        end

        data, ddata, retcode = integrate_model(
            model_params, x0, datasetting.ti, datasetting.tf, 
            datasetting.dt, datasetting.model_type, datasetting.N;
            approx_derivative=datasetting.approx_derivative
        )

        if isnothing(datasetting.ICs)
            if retcode in (:Unstable, :Terminated, :Failure, :MaxIters, :DtLessThanMin, :ConvergenceFailure)
                if datasetting.keep_unstable
                    @info "Attempted IC $(ct+1). Return code: $(string(retcode)). Keeping unstable trajectory..."
                    @info "Filter out unstable trajectory data.."
                    # filter out large values going to infinity
                    data = data[:,1:datasetting.DS:end]
                    # Filter with infinity norm
                    filter_indices = findall(vec(maximum(abs, data, dims=1)) .< datasetting.filter_tol)
                    filter_indices = filter_indices |> sort |> unique
                    @info "Number of filtered data points: $(length(filter_indices))."
                    push!(X, data[:, filter_indices])
                    push!(Xdot, ddata[:, filter_indices])

                    ct += 1
                else
                    @info "Attempted IC $(ct+1). Return code: $(string(retcode)). Requires stable trajectory data. Retrying..."
                    continue
                end
            elseif retcode in (:Success, :Default)
                @info "Filter out data points outside the domain of interest.."
                data = data[:,1:datasetting.DS:end]
                # Filter with infinity norm
                filter_indices = findall(vec(maximum(abs, data, dims=1)) .< datasetting.filter_tol)
                filter_indices = filter_indices |> sort |> unique
                @info "Number of filtered data points: $(length(filter_indices))."
                push!(X, data[:, filter_indices])
                push!(Xdot, ddata[:, filter_indices])

                # push!(X, data[:,1:datasetting.DS:end])
                # push!(Xdot, ddata[:,1:datasetting.DS:end])
                ct += 1
                @info "$(string(retcode)) for IC $ct."
            else
                error("Invalid retcode: $(retcode)")
            end
        else
            @info "Using provided IC $(ct+1). Termination status: $(string(retcode))."

            if retcode == :Unstable
                if datasetting.keep_unstable
                    @info "Filter out unstable trajectory data.."
                    # filter out large values going to infinity
                    data = data[:,1:datasetting.DS:end]

                    # Filter with infinity norm
                    filter_indices = findall(vec(maximum(abs, data, dims=1)) .< datasetting.filter_tol)
                    filter_indices = filter_indices |> sort |> unique
                    @info "Number of filtered data points: $(length(filter_indices))."
                    push!(X, data[:, filter_indices])
                    push!(Xdot, ddata[:, filter_indices])
                    ct += 1
                else
                    @info "Reject unstable trajectory data.."
                    ct += 1
                end
            else
                @info "Filter out data points outside the domain of interest.."
                data = data[:,1:datasetting.DS:end]
                # Filter with infinity norm
                filter_indices = findall(vec(maximum(abs, data, dims=1)) .< datasetting.filter_tol)
                filter_indices = filter_indices |> sort |> unique
                @info "Number of filtered data points: $(length(filter_indices))."
                push!(X, data[:, filter_indices])
                push!(Xdot, ddata[:, filter_indices])

                # push!(X, data[:,1:datasetting.DS:end])
                # push!(Xdot, ddata[:,1:datasetting.DS:end])
                ct += 1
            end
        end
    end
    X = reduce(hcat, X)
    Xdot = reduce(hcat, Xdot)

    return X, Xdot
end