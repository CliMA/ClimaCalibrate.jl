using Test, Distributed, Logging
import ClimaCalibrate

# Blocking version of add_workers for test
function add_workers_and_wait(n; timeout = 1200, kwargs...)
    ids = fetch(ClimaCalibrate.add_workers(n; kwargs...))
    pool = ClimaCalibrate.Backend.Workers.GLOBAL_WORKER_POOL
    tstart = time()
    while !all(id -> id in pool.workers, ids)
        (time() - tstart) > timeout &&
            error("Workers did not initialize within $(timeout)s")
        sleep(0.5)
    end
    return ids
end

@testset "PBSManager Unit Tests" begin
    @test ClimaCalibrate.get_manager() == ClimaCalibrate.PBSManager(1)
    p = add_workers_and_wait(1; time = 5, device = :gpu, q = "develop@desched1")
    @test nprocs() == length(p) + 1
    @test workers() == p
    # The worker is registered with its batch job
    rows = ClimaCalibrate.Backend.Workers.worker_rows(;
        states = (ClimaCalibrate.Backend.Workers.READY,),
    )
    @test length(rows) == 1
    @test only(rows).pid == only(p)
    @test !isnothing(only(rows).job_id)
    group = ClimaCalibrate.Backend.Workers.group_row(
        ClimaCalibrate.Backend.Workers.worker_registry(),
        only(rows).group_id,
    )
    @test group.cluster == :pbs
    @test remotecall_fetch(myid, 2) == 2
    @test remotecall_fetch(+, p[1], 1, 1) == 2
    # Test that the worker is configured correctly
    @test remotecall_fetch(pwd, p[1]) == pwd()
    @test remotecall_fetch(Base.active_project, p[1]) == Base.active_project()
    @test remotecall_fetch(global_logger, p[1]) isa
          Base.CoreLogging.SimpleLogger

    rmprocs(p)
    @test nprocs() == 1
    @test workers() == [1]
end

@testset "PBSManager - multiple processes" begin
    out_file = "pbs_unit_test.out"
    p = addprocs(
        ClimaCalibrate.PBSManager(2),
        o = out_file,
        q = "develop@desched1",
        A = "UCIT0011",
        l_select = "1:ncpus=1:ngpus=1",
        l_walltime = "00:05:00",
    )
    @test nprocs() == length(p) + 1
    @test workers() == p
    @test remotecall_fetch(+, p[1], 1, 1) == 2

    @everywhere using ClimaCalibrate
    # Test function with no arguments
    p = workers()
    @test ClimaCalibrate.map_remotecall_fetch(myid) == p

    # Single argument
    x = rand(5)
    @test ClimaCalibrate.map_remotecall_fetch(identity, x) == fill(x, length(p))

    # multiple arguments
    @test ClimaCalibrate.map_remotecall_fetch(+, 2, 3) == fill(5, length(p))

    # Test specified workers list
    @test length(ClimaCalibrate.map_remotecall_fetch(myid; workers = p[1:2])) ==
          2

    # Test with more complex data structure
    d = Dict("a" => 1, "b" => 2)
    @test ClimaCalibrate.map_remotecall_fetch(identity, d) == fill(d, length(p))

    loggers = ClimaCalibrate.set_worker_loggers()
    @test length(loggers) == length(p)
    @test typeof(loggers) == Vector{Base.CoreLogging.SimpleLogger}

    rmprocs(p)
    @test nprocs() == 1
    @test workers() == [1]

    # Each worker is submitted individually and writes to `<o>-<i>.out`
    for i in 1:2
        @test isfile("$out_file-$i.out")
        rm("$out_file-$i.out")
    end
end

@testset "PBSManager - two workers per node" begin
    # Two workers in one allocation. Each worker must see its own
    # GPU index and join the pool like an individually-submitted worker.
    p = add_workers_and_wait(
        2;
        time = 10,
        device = :gpu,
        workers_per_node = 2,
        q = "develop@desched1",
    )
    @test length(p) == 2
    @test workers() == p

    visible = map(p) do w
        Distributed.remotecall_fetch(() -> get(ENV, "CUDA_VISIBLE_DEVICES", ""), w)
    end
    @test sort(visible) == ["0", "1"]

    @test ClimaCalibrate.map_remotecall_fetch(myid) == p

    rmprocs(p)
    @test nprocs() == 1
end

@testset "PBSManager - missing TMPDIR" begin
    # `qsub` copies the job script into TMPDIR but does not create the
    # directory, so `add_workers` creates TMPDIR if it is missing
    tmpdir = joinpath(mktempdir(), "tmp")
    p = add_workers_and_wait(
        1;
        time = 5,
        device = :gpu,
        q = "develop@desched1",
        env = ["TMPDIR" => tmpdir],
    )
    @test isdir(tmpdir)

    rmprocs(p)
    @test nprocs() == 1
end
