using Test
import ClimaCalibrate

@testset "Construct backends from configs" begin
    directives =
        [:ntasks => 1, :gpus_per_task => 1, :cpus_per_task => 12, :time => 720]
    modules = ["climacommon"]
    env_vars =
        ["CLIMACOMMS_CONTEXT" => "SINGLETON", "CLIMACOMMS_DEVICE" => "CUDA"]
    pbs_config = ClimaCalibrate.PBSConfig(; directives, modules, env_vars)
    slurm_config = ClimaCalibrate.SlurmConfig(; directives, modules, env_vars)

    function is_equal_backend(x, y)
        typeof(x) === typeof(y) || return false
        return all(
            name -> getfield(x, name) == getfield(y, name),
            fieldnames(typeof(x)),
        )
    end

    derecho_backend =
        ClimaCalibrate.DerechoBackend(; directives, modules, env_vars)
    @test is_equal_backend(derecho_backend.hpc_config, pbs_config)

    clima_backend =
        ClimaCalibrate.ClimaGPUBackend(; directives, modules, env_vars)
    @test is_equal_backend(clima_backend.hpc_config, slurm_config)

    caltech_hpc_backend =
        ClimaCalibrate.CaltechHPCBackend(; directives, modules, env_vars)
    @test is_equal_backend(caltech_hpc_backend.hpc_config, slurm_config)

    gcp_backend =
        @test_logs (:warn, r"Loading modules is not supported") ClimaCalibrate.GCPBackend(;
            directives,
            modules,
            env_vars,
        )
    @test is_equal_backend(gcp_backend.hpc_config, slurm_config)
end

@testset "JobInfo" begin
    backend = ClimaCalibrate.CaltechHPCBackend(; directives = [:time => 60])
    script = "#!/bin/bash\n#SBATCH --time=01:00:00\n\nsrun julia\n"
    job = ClimaCalibrate.JobInfo(backend, 101, script)

    # One line, so that vectors of jobs and interpolation print cleanly
    @test repr(job) == "JobInfo(101, CaltechHPCBackend)"
    @test "$job" == "JobInfo(101, CaltechHPCBackend)"
    @test repr([job, job]) ==
          "ClimaCalibrate.Backend.JobInfo[JobInfo(101, CaltechHPCBackend), JobInfo(101, CaltechHPCBackend)]"

    # Blank lines of the script are not indented
    @test repr(MIME"text/plain"(), job) == """
    Backend: CaltechHPCBackend
    Job ID:  101
    Script:
      #!/bin/bash
      #SBATCH --time=01:00:00

      srun julia"""

    # PBS job ids are strings
    derecho_backend =
        ClimaCalibrate.DerechoBackend(; directives = [:time => 60])
    @test repr(ClimaCalibrate.JobInfo(derecho_backend, "123.desched1", "")) ==
          "JobInfo(\"123.desched1\", DerechoBackend)"
end

@testset "HPCBackend" begin
    backend = ClimaCalibrate.CaltechHPCBackend(;
        directives = [:time => 60, :ntasks => 1],
        modules = ["climacommon"],
    )
    push!(backend.job_records, ClimaCalibrate.JobInfo(backend, 101, ""))
    @test sprint(show, backend) == """
    CaltechHPCBackend: one Slurm job per ensemble member
    Failure rate:   0.5
    Job timeout:    1 day
    Jobs submitted: 1
    Modules:        climacommon
    Directives:
      #SBATCH --time=01:00:00
      #SBATCH --ntasks=1
      #SBATCH --gpus-per-task=0
    Environment variables:
      export CLIMACOMMS_DEVICE="CPU"
      export CLIMACOMMS_CONTEXT="MPI\""""

    # Directives are shown as PBS receives them, not as they were passed
    derecho_backend = ClimaCalibrate.DerechoBackend(;
        directives = [
            :time => 60,
            :ntasks => 2,
            :cpus_per_task => 16,
            :gpus_per_task => 4,
        ],
    )
    shown = sprint(show, derecho_backend)
    @test startswith(shown, "DerechoBackend: one PBS job per ensemble member")
    @test occursin("  #PBS -l select=2:ncpus=16:ngpus=4:mpiprocs=4\n", shown)

    # GCPBackend does not load the modules it is given
    gcp_backend =
        @test_logs (:warn, r"Loading modules is not supported") ClimaCalibrate.GCPBackend(;
            directives = [:time => 60],
            modules = ["climacommon"],
        )
    @test occursin("Modules:        none\n", sprint(show, gcp_backend))
end
