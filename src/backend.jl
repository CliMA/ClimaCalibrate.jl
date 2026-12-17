"""
    ClimaCalibrate.Backend

Where an ensemble member's forward model runs, and how it is submitted.

A backend is the only thing that changes when a calibration moves from a laptop
to a cluster: [`JuliaBackend`](@ref) runs members one at a time in the current
process, [`WorkerBackend`](@ref) distributes them over Distributed.jl workers,
and each [`HPCBackend`](@ref) submits one scheduler job per member.

This module also holds the scheduler plumbing the HPC backends need: the job
configs ([`SlurmConfig`](@ref), [`PBSConfig`](@ref)), job submission and
cancellation ([`submit_job`](@ref), [`cancel_job`](@ref)), and job status
([`JobStatus`](@ref), [`job_status`](@ref)).
"""
module Backend

import Distributed
import Reexport: @reexport
import ..ClimaCalibrate: print_aligned, _format_duration, _print_block

export HPCBackend,
    SlurmBackend,
    JuliaBackend,
    WorkerBackend,
    DerechoBackend,
    GCPBackend,
    ClimaGPUBackend,
    CaltechHPCBackend,
    backend_type,
    JobInfo,
    JobStatus,
    job_status,
    ispending,
    isrunning,
    issuccess,
    isfailed,
    iscompleted,
    submit_job,
    requeue_job,
    cancel_job,
    cancel_jobs_at_exit,
    job_records,
    write_job_script,
    make_job_script

include("backends/config.jl")

"""
    AbstractBackend

Where an ensemble member's forward model runs.

The backend is the only thing that changes when a calibration moves from a
laptop to a cluster; `calibrate` dispatches on it to run an iteration's members.

Subtypes:
- [`JuliaBackend`](@ref): one member at a time, in the current process.
- [`WorkerBackend`](@ref): members distributed over Distributed.jl workers.
- [`HPCBackend`](@ref): one scheduler job per member.

# Interface
Subtypes must implement `Calibration.run_iteration(backend, interface, iter,
ensemble_size, output_dir)` and have a `failure_rate` field. See
[`failure_rate`](@ref).
"""
abstract type AbstractBackend end

"""
    JobStatus

An enum representing the current status of a job.

# Values
- `PENDING`: The job is queued and waiting to be scheduled.
- `RUNNING`: The job is currently executing.
- `COMPLETED`: The job finished running.
- `FAILED`: The job terminated with an error as reported by the scheduler.

Use [`ispending`](@ref), [`isrunning`](@ref), [`issuccess`](@ref),
[`isfailed`](@ref), and [`iscompleted`](@ref) to query the status of a
[`JobInfo`](@ref). Each of those queries the scheduler, so ask once and test the
result rather than calling several of them on the same job.

# Examples
```julia
status = ClimaCalibrate.job_status(job)
ClimaCalibrate.iscompleted(status) && ClimaCalibrate.isfailed(status)
```

See also [`job_status`](@ref).
"""
@enum JobStatus begin
    PENDING
    RUNNING
    COMPLETED
    FAILED
end

"""
    DEFAULT_FAILURE_RATE

The fraction of an iteration's ensemble members that may fail before the
calibration is halted.
"""
const DEFAULT_FAILURE_RATE = 0.5

"""
    JuliaBackend(; failure_rate = $DEFAULT_FAILURE_RATE)

Run the ensemble members one at a time in the current process.

# Keyword Arguments
- `failure_rate::Float64`: The fraction of an iteration's ensemble members that
  may fail before the calibration is halted `[-]`. The default is
  $DEFAULT_FAILURE_RATE.

# Examples
```julia
backend = ClimaCalibrate.JuliaBackend()
tolerant = ClimaCalibrate.JuliaBackend(; failure_rate = 0.9)
```
"""
Base.@kwdef struct JuliaBackend <: AbstractBackend
    failure_rate::Float64 = DEFAULT_FAILURE_RATE
end

"""
    failure_rate(backend)

Return the fraction of an iteration's ensemble members that may fail before
`backend` halts the calibration.
"""
failure_rate(backend::AbstractBackend) = backend.failure_rate

"""
    EMPTY_POOL_TIMEOUT

The default number of seconds a `WorkerBackend` iteration will wait on an empty
worker pool before erroring, so an asynchronous calibration cannot hang forever
when no workers ever start.
"""
const EMPTY_POOL_TIMEOUT = 6 * 3600

"""
    WorkerBackend(; failure_rate, worker_pool, empty_pool_timeout)

Run each ensemble member's forward model on a Distributed.jl worker.

Members are handed to workers as they become free, so a calibration can start
before all workers have connected. Add workers with [`add_workers`](@ref) on a
cluster, or with `Distributed.addprocs` locally; see [`SlurmManager`](@ref) and
[`PBSManager`](@ref) for the Slurm and PBS cluster managers.

# Keyword Arguments
- `failure_rate::Float64`: The fraction of an iteration's ensemble members that
  may fail before the calibration is halted `[-]`. The default is
  $DEFAULT_FAILURE_RATE.
- `worker_pool`: A worker pool created from the workers available.
- `empty_pool_timeout::Int`: How long (in seconds) an iteration will wait on an
  empty worker pool before erroring, so an asynchronous calibration cannot hang
  forever when no workers ever start. Defaults to `$EMPTY_POOL_TIMEOUT`.

# Examples
```julia
wait(ClimaCalibrate.add_workers(4; cluster = :local))
ClimaCalibrate.@worker_setup include("my_model.jl")
backend = ClimaCalibrate.WorkerBackend()
```
"""
Base.@kwdef struct WorkerBackend{WORKERPOOL <: Distributed.WorkerPool} <:
                   AbstractBackend
    failure_rate::Float64 = DEFAULT_FAILURE_RATE
    worker_pool::WORKERPOOL = calibration_worker_pool()
    empty_pool_timeout::Int = EMPTY_POOL_TIMEOUT
end

"""
    Base.show(io::IO, backend::WorkerBackend)

Show the number of workers in the worker pool, the failure rate, and the empty
pool timeout of `backend`.
"""
function Base.show(io::IO, backend::WorkerBackend)
    println(io, "WorkerBackend: ensemble members run on Distributed.jl workers")
    print_aligned(
        io,
        [
            "Workers" => length(backend.worker_pool),
            "Failure rate" => backend.failure_rate,
            "Empty pool timeout" =>
                _format_duration(backend.empty_pool_timeout),
        ],
    )
    print(io, "See worker_rows() for the state, job, and log of each worker")
end

"""
    HPCBackend <: AbstractBackend

Backend that submits one scheduler job per ensemble member.

Each job starts a fresh Julia process, includes the file returned by
`ClimaCalibrate.model_interface_filepath`, and runs one member's forward model.
Prefer this over [`WorkerBackend`](@ref) when forward models are long-running,
need internal parallelism, or will not all fit in one allocation.

Subtypes:
- [`SlurmBackend`](@ref): the Slurm clusters.
- [`DerechoBackend`](@ref): NSF NCAR Derecho, which uses PBS.
"""
abstract type HPCBackend <: AbstractBackend end

"""
    SlurmBackend <: HPCBackend

Abstract supertype for the clusters that use the Slurm scheduler:
[`CaltechHPCBackend`](@ref), [`ClimaGPUBackend`](@ref), and
[`GCPBackend`](@ref).

Job submission, status queries, and cancellation are implemented once for this
type; the concrete backends differ only in which modules they load and how they
launch MPI.
"""
abstract type SlurmBackend <: HPCBackend end

"""
    JOB_TIMEOUT

The default number of seconds an `HPCBackend` iteration waits for a running job
before giving up, so that a scheduler which stops reporting cannot hang a
calibration indefinitely.
"""
const JOB_TIMEOUT = 24 * 3600

"""
    job_timeout(backend::HPCBackend)

Return the number of seconds `backend` waits for a running job before giving up.

The clock starts when a job leaves the queue, so time spent waiting for an
allocation does not count against it.
"""
job_timeout(backend::HPCBackend) = backend.job_timeout

"""
    JobInfo

A submitted scheduler job: which backend submitted it, its scheduler ID, and the
script it runs.

Returned by [`submit_job`](@ref), and the argument to [`job_status`](@ref),
[`cancel_job`](@ref), and [`requeue_job`](@ref).
"""
struct JobInfo
    backend::HPCBackend
    id::Union{Int64, String}
    job_script::String
end

"""
    Base.show(io::IO, job::JobInfo)

Print the job id and backend of `job` on one line.
"""
function Base.show(io::IO, job::JobInfo)
    print(io, "JobInfo(")
    show(io, job.id)
    print(io, ", ", nameof(typeof(job.backend)), ")")
end

"""
    Base.show(io::IO, ::MIME"text/plain", job::JobInfo)

Show the backend, job id, and job script of `job`.
"""
function Base.show(io::IO, ::MIME"text/plain", job::JobInfo)
    print_aligned(
        io,
        ["Backend" => nameof(typeof(job.backend)), "Job ID" => job.id],
    )
    _print_block(io, "Script", job.job_script)
end

"""
    CaltechHPCBackend(config::SlurmConfig)
    CaltechHPCBackend(; directives, modules, env_vars, failure_rate, job_timeout)

Submit one scheduler job per ensemble member to Caltech's [high-performance computing cluster](https://www.hpc.caltech.edu/).

# Examples
```julia
backend = ClimaCalibrate.CaltechHPCBackend(;
    directives = [:time => 60, :ntasks => 1, :cpus_per_task => 8],
    modules = ["climacommon"],
)

# `gpus_per_task => 1` becomes `gres => "gpu:p100:1"`
backend = ClimaCalibrate.CaltechHPCBackend(;
    directives = [:time => 60, :ntasks => 1, :gpus_per_task => 1],
    modules = ["climacommon"],
)

# For another GPU type, pass a `gres` instead of `gpus_per_task`
backend = ClimaCalibrate.CaltechHPCBackend(;
    directives = [:time => 60, :ntasks => 1, :gres => "gpu:v100:1"],
    modules = ["climacommon"],
)
```

See also [`failure_rate`](@ref).
"""
struct CaltechHPCBackend <: SlurmBackend
    hpc_config::SlurmConfig
    job_records::Vector{JobInfo}
    failure_rate::Float64
    job_timeout::Int
end

function CaltechHPCBackend(
    config::SlurmConfig;
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
)
    (; directives, modules, env_vars) = config
    directives = _adapt_directives(CaltechHPCBackend, directives)
    config = SlurmConfig(directives, modules, env_vars)
    return CaltechHPCBackend(config, JobInfo[], failure_rate, job_timeout)
end

CaltechHPCBackend(;
    directives = [],
    modules = [],
    env_vars = [],
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
) = CaltechHPCBackend(
    SlurmConfig(; directives, modules, env_vars);
    failure_rate,
    job_timeout,
)

"""
    ClimaGPUBackend(config::SlurmConfig)
    ClimaGPUBackend(; directives, modules, env_vars, failure_rate, job_timeout)

Submit one scheduler job per ensemble member to CliMA's private GPU server.

The second form builds the `SlurmConfig` from its keyword arguments.

# Examples
```julia
backend = ClimaCalibrate.ClimaGPUBackend(;
    directives = [:time => 60, :ntasks => 1, :cpus_per_task => 8],
    modules = ["climacommon"],
)
```

See also [`failure_rate`](@ref).
"""
struct ClimaGPUBackend <: SlurmBackend
    hpc_config::SlurmConfig
    job_records::Vector{JobInfo}
    failure_rate::Float64
    job_timeout::Int
end

ClimaGPUBackend(
    config::SlurmConfig;
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
) = ClimaGPUBackend(config, JobInfo[], failure_rate, job_timeout)

ClimaGPUBackend(;
    directives = [],
    modules = [],
    env_vars = [],
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
) = ClimaGPUBackend(
    SlurmConfig(; directives, modules, env_vars);
    failure_rate,
    job_timeout,
)

"""
    GCPBackend(config::SlurmConfig)
    GCPBackend(; directives, modules, env_vars, failure_rate, job_timeout)

Submit one scheduler job per ensemble member to CliMA's private GCP server.

The second form builds the `SlurmConfig` from its keyword arguments.

# Examples
```julia
backend = ClimaCalibrate.GCPBackend(;
    directives = [:time => 60, :ntasks => 1, :cpus_per_task => 8],
    modules = ["climacommon"],
)
```

See also [`failure_rate`](@ref).
"""
struct GCPBackend <: SlurmBackend
    hpc_config::SlurmConfig
    job_records::Vector{JobInfo}
    failure_rate::Float64
    job_timeout::Int
end

function GCPBackend(
    config::SlurmConfig;
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
)
    isempty(config.modules) ||
        @warn "Loading modules is not supported by the backend. Not loading any modules specified by the backend"
    return GCPBackend(config, JobInfo[], failure_rate, job_timeout)
end

GCPBackend(;
    directives = [],
    modules = [],
    env_vars = [],
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
) = GCPBackend(
    SlurmConfig(; directives, modules, env_vars);
    failure_rate,
    job_timeout,
)

"""
    DerechoBackend(config::PBSConfig)
    DerechoBackend(; directives, modules, env_vars, failure_rate, job_timeout)

Submit one scheduler job per ensemble member to NSF NCAR's [Derecho supercomputing system](https://ncar-hpc-docs.readthedocs.io/en/latest/compute-systems/derecho/).

The second form builds the `PBSConfig` from its keyword arguments.

# Examples
```julia
backend = ClimaCalibrate.DerechoBackend(;
    directives = [:time => 60, :ntasks => 1, :cpus_per_task => 8],
    modules = ["climacommon"],
)
```

See also [`failure_rate`](@ref).
"""
struct DerechoBackend <: HPCBackend
    hpc_config::PBSConfig
    job_records::Vector{JobInfo}
    failure_rate::Float64
    job_timeout::Int
end

DerechoBackend(
    config::PBSConfig;
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
) = DerechoBackend(config, JobInfo[], failure_rate, job_timeout)

DerechoBackend(;
    directives = [],
    modules = [],
    env_vars = [],
    failure_rate = DEFAULT_FAILURE_RATE,
    job_timeout = JOB_TIMEOUT,
) = DerechoBackend(
    PBSConfig(; directives, modules, env_vars);
    failure_rate,
    job_timeout,
)

"""
    job_records(backend::HPCBackend)

Return a vector of `JobInfo`s that were requested with `backend`.
"""
function job_records(backend::HPCBackend)
    return backend.job_records
end

"""
    Base.show(io::IO, backend::HPCBackend)

Show the failure rate, job timeout, number of submitted jobs, modules,
directives, and environment variables of `backend`.
"""
function Base.show(io::IO, backend::HPCBackend)
    (; hpc_config) = backend
    scheduler = backend isa SlurmBackend ? "Slurm" : "PBS"
    # GCPBackend sets up its own environment instead of loading modules
    modules =
        backend isa GCPBackend || isempty(hpc_config.modules) ? "none" :
        join(hpc_config.modules, ", ")
    println(
        io,
        nameof(typeof(backend)),
        ": one $scheduler job per ensemble member",
    )
    print_aligned(
        io,
        [
            "Failure rate" => backend.failure_rate,
            "Job timeout" => _format_duration(job_timeout(backend)),
            "Jobs submitted" => length(job_records(backend)),
            "Modules" => modules,
        ],
    )
    _print_block(io, "Directives", generate_directives(hpc_config))
    println(io)
    _print_block(io, "Environment variables", generate_env_vars(hpc_config))
end

"""
    write_job_script(filepath, job::JobInfo)

Write the job scheduler script for `job` to `filepath`.

This is useful for debugging the script that was submitted to the backend.
"""
function write_job_script(filepath, job::JobInfo)
    write(filepath, job.job_script)
    return nothing
end

# Generic functions for getting the status of a job and cancelling and requeuing
# jobs.
#
# It is the responsibility of the `HPCBackend`s to implement these functions
# themselves. See `slurm.jl` and `pbs.jl` for these implementations.
"""
    job_status(job::JobInfo)

Return the current job status.

See [`JobStatus`](@ref).
"""
job_status(job::JobInfo) = job_status(job.backend, job)

"""
    cancel_job(job::JobInfo)

Cancel the `job`.
"""
cancel_job(job::JobInfo) = cancel_job(job.backend, job)

"""
    requeue_job(job::JobInfo)

Requeue `job` by cancelling the job and resubmitting it again.

This function will requeue the job even if the `job` is completed.
"""
function requeue_job(job::JobInfo)
    # For slurm jobs, one option is to use scontrol requeue, but this would
    # involve defining extra methods for requeue_job to dispatch on the backend
    (; id) = job
    try
        # For both slurm (scancel) and PBS (qdel), cancel_job is a no-op if the
        # job is already completed
        cancel_job(job)
        job_info = submit_job(job.backend, job.job_script)
        println("Requeuing scheduled job $id")
        return job_info
    catch e
        println("Failed to requeue job $id: ", e)
        return nothing
    end
end

# Each predicate has a `JobStatus` method as well as a `JobInfo` one. Querying a
# `JobInfo` shells out to the scheduler, so a caller that needs more than one
# predicate should call `job_status` once and ask about the result.
"""
    ispending(job::JobInfo)
    ispending(status::JobStatus)

Return `true` if `job` is pending (i.e. waiting to be scheduled).
"""
ispending(status::JobStatus) = status == PENDING
ispending(job::JobInfo) = ispending(job_status(job))

"""
    isrunning(job::JobInfo)
    isrunning(status::JobStatus)

Return `true` if `job` is currently running.
"""
isrunning(status::JobStatus) = status == RUNNING
isrunning(job::JobInfo) = isrunning(job_status(job))

"""
    issuccess(job::JobInfo)
    issuccess(status::JobStatus)

Return `true` if `job` completed successfully.
"""
issuccess(status::JobStatus) = status == COMPLETED
issuccess(job::JobInfo) = issuccess(job_status(job))

"""
    isfailed(job::JobInfo)
    isfailed(status::JobStatus)

Return `true` if `job` failed.
"""
isfailed(status::JobStatus) = status == FAILED
isfailed(job::JobInfo) = isfailed(job_status(job))

"""
    iscompleted(job::JobInfo)
    iscompleted(status::JobStatus)

Return `true` if `job` has finished, either successfully or with a failure.
"""
iscompleted(status::JobStatus) = isfailed(status) || issuccess(status)
iscompleted(job::JobInfo) = iscompleted(job_status(job))

"""
    cancel_jobs_at_exit(backend::HPCBackend)

Register an exit hook to cancel all jobs submitted by `backend` when the Julia
process exits.
"""
function cancel_jobs_at_exit(backend::HPCBackend)
    # `calibrate` registers this, and a session may call `calibrate` more than
    # once with the same backend. Registering the hook twice would cancel all
    # job twice
    backend in ATEXIT_REGISTERED_BACKENDS && return nothing
    push!(ATEXIT_REGISTERED_BACKENDS, backend)

    cancel_backend_jobs = () -> begin
        for job in job_records(backend)
            # Asking the scheduler which jobs are still alive runs one `qstat`
            # per job on PBS, so the polling loop records the ones it saw finish
            job_finished(job) && continue
            cancel_job(job)
        end
    end
    atexit(cancel_backend_jobs)
    return nothing
end

"""
    mark_job_finished!(job::JobInfo)
    job_finished(job::JobInfo)

Record that `job` has left the scheduler, and read that record back.

[`cancel_jobs_at_exit`](@ref) uses this to cancel the jobs that are still
running when the process exits. Cancelling a finished job runs a `scancel` or
`qdel` that reports an error the user can do nothing about.
"""
mark_job_finished!(job::JobInfo) = (push!(FINISHED_JOBS, job); nothing)

job_finished(job::JobInfo) = job in FINISHED_JOBS

# Held by identity: `JobInfo` is compared field by field, and two members can
# share a job script
const FINISHED_JOBS = Base.IdSet{JobInfo}()

# Backends whose jobs are already scheduled for cancellation at exit. Held by
# identity: two backends with equal configs are still separate job pools
const ATEXIT_REGISTERED_BACKENDS = Base.IdSet{HPCBackend}()

"""
    backend_type()

Return the `AbstractBackend` *type* that suits the current machine, identified
by `gethostname()`. Defaults to [`JuliaBackend`](@ref) when the host matches no
known cluster.

This returns a type, not a backend that `calibrate` accepts. Construct a backend
by calling the type. When it is an `HPCBackend`, pass a config with
`backend_type()(; directives, modules, env_vars)`; a [`JuliaBackend`](@ref) takes
none of those and is built with `JuliaBackend()`.
"""
function backend_type()
    # TODO: Add WorkerBackend as default if there are multiple workers
    HOSTNAMES = [
        (r"^clima\.gps\.caltech\.edu$", ClimaGPUBackend),
        (r"^login[1-4]\.cm\.cluster$", CaltechHPCBackend),
        (r"^hpc-\d\d-\d\d\.cm\.cluster$", CaltechHPCBackend),
        (r"^hpc\d+-slurm-login-\d+$", GCPBackend),
        (r"^hpc\d+-a\d+nodeset-\d+$", GCPBackend),
        (r"^cron$", DerechoBackend),  # Buildkite job launcher on Derecho
        (r"derecho([1-8])$", DerechoBackend),
        (r"dec\d+$", DerechoBackend),  # CPU nodes
        (r"deg(\d\d\d\d)$", DerechoBackend), # GPU nodes
    ]

    for (pattern, backend) in HOSTNAMES
        !isnothing(match(pattern, gethostname())) && return backend
    end

    return JuliaBackend
end

"""
    _run_capturing_output(cmd)

Run `cmd`, returning `(stdout, stderr, exit_code)` with both streams stripped of
surrounding whitespace.

Submission commands carry the whole environment (`sbatch`/`qsub` are handed one
with the scheduler's own variables removed), and a `ProcessFailedException`
prints that environment. Reporting what the command wrote to `stderr` instead
puts the scheduler's own diagnostic, which is one line, where a reader will see
it.
"""
function _run_capturing_output(cmd::Base.AbstractCmd)
    out = IOBuffer()
    err = IOBuffer()
    process = run(
        pipeline(ignorestatus(cmd); stdout = out, stderr = err);
        wait = true,
    )
    return strip(String(take!(out))),
    strip(String(take!(err))),
    process.exitcode
end

"""
    _ensure_tmpdir(env)

Create the directory `env["TMPDIR"]` if it does not exist. Do nothing when `env`
has no `TMPDIR`.

For PBS, it is recommeneded that `TMPDIR` is set and `mkdir` is called to make
the directory. See
https://ncar-hpc-docs.readthedocs.io/en/latest/pbs/storing-temporary-files/#batch-use
"""
function _ensure_tmpdir(env)
    haskey(env, "TMPDIR") && mkpath(env["TMPDIR"])
    return nothing
end

include("backends/slurm.jl")
include("backends/pbs.jl")
include("backends/workers.jl")
@reexport using .Workers

end
