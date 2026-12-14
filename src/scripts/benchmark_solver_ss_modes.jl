using LinearAlgebra, Printf, Statistics
include(joinpath(@__DIR__,"..","stiffness.jl"))
include(joinpath(@__DIR__,"..","surface_stiffness.jl"))
include(joinpath(@__DIR__,"..","ss_dispatch.jl"))
include(joinpath(@__DIR__,"..","structured_mesh.jl"))

function ss_block(nodes,elements,mode)
    A=zeros(3size(nodes,1),3size(nodes,1))
    assemble_surface_stiffness!(A,elements,nodes;
        rtol=1e-4,atol=1e-10,maxevals=100_000,
        ss_mode=mode,surface_part=:ss,progress=false)
    return A
end

function main()
    m=ARGS==["--small"] ? 1 : 2
    nodes,elements=if isempty(ARGS) || ARGS==["--tet"]
        ([0. 0. 0.;1. 0. 0.;0. 1. 0.;0. 0. 1.],reshape([1,2,3,4],1,4))
    else
        structured_box_mesh(m,m,1;lz=0.1)
    end
    println("mesh: ",size(elements,1)," tetrahedra; ",3size(nodes,1)," DOFs")
    println("mode,ss_median_s,ss_relative_frobenius_difference")
    ref=ss_block(nodes,elements,:legacy)
    for mode in (:legacy,:dispatch,:audited)
        M=ss_block(nodes,elements,mode)
        seconds=median([@elapsed ss_block(nodes,elements,mode) for _ in 1:3])
        @assert isfinite(norm(M)) && (issymmetric(M) || norm(M-M')/norm(M)<1e-13)
        @printf("%s,%.8g,%.8g\n",mode,seconds,norm(M-ref)/norm(ref))
    end
end

function audit_fixture()
    nodes,elements=structured_box_mesh(3,2,2;lx=1.2,ly=0.8,lz=0.24)
    nodes[:,1] .+= 0.21 .* nodes[:,2] .+ 0.18 .* nodes[:,3]
    fast=ss_block(nodes,elements,:dispatch)
    audit=ss_block(nodes,elements,:audited)
    @assert norm(fast-audit)>0
    for mode in (:dispatch,:audited)
        seconds=median([@elapsed ss_block(nodes,elements,mode) for _ in 1:3])
        @printf("audit fixture %s, SS %.6f s\n",mode,seconds)
    end
    @printf("audit itself changes SS by relative %.6g\n",norm(fast-audit)/norm(fast))
end

abspath(PROGRAM_FILE)==abspath(@__FILE__) &&
    (ARGS==["--audit-fixture"] ? audit_fixture() : main())
