include("benchmark_solver_ss_modes.jl")
include(joinpath(@__DIR__,"..","volume.jl"))
include("benchmark_semianalytic_small_mesh.jl")

function run_all()
    nodes,elements=structured_box_mesh(1,1,1;lz=0.1)
    n=3size(nodes,1)
    M=zeros(n,n)
    b=zeros(n)
    assemble_mass!(M,elements,nodes,100.)
    assemble_load!(b,elements,nodes,1.)
    # Use one Euler formulation throughout. The fast version changes the
    # order of evaluation, retaining the normal weights and Euler prefactors.
    legacy_vv(a,b)=tet_tet_integral_facets(a,b;rtol=1e-4,atol=1e-9,maxevals=100_000)
    legacy_sv(a,b)=sum(facet_facet_sv_vector(a,(p,q,r),n;
        rtol=1e-4,atol=1e-9,maxevals=100_000) for (p,q,r,n) in tet_facets(b...))/2
    fast_vv(a,b)=vv_hybrid(a,b,15)
    fast_sv(a,b)=sv_hybrid(a,b,15)
    function evaluate(mode,vv,sv)
        tss=@elapsed SS=ss_block(nodes,elements,mode)
        trial=assemble_trial(nodes,elements,vv,sv)
        D=SS+trial.VV+trial.mixed
        A=M+D
        tsolve=@elapsed u=A\b
        return (;SS,VV=trial.VV,mixed=trial.mixed,D,u,tss,tvv=trial.vv_time,
                tsv=trial.mixed_time,tsolve,residual=norm(A*u-b)/norm(b))
    end
    # Warm individual kernels, matrix scatter and the solve before measuring.
    sample_nodes=[0. 0. 0.;1. 0. 0.;0. 1. 0.;0. 0. 1.]
    sample_elements=reshape([1,2,3,4],1,4)
    ss_block(sample_nodes,sample_elements,:legacy)
    ss_block(sample_nodes,sample_elements,:dispatch)
    assemble_trial(sample_nodes,sample_elements,legacy_vv,legacy_sv)
    assemble_trial(sample_nodes,sample_elements,fast_vv,fast_sv)
    M\b
    println("mesh: $(size(elements,1)) tetrahedra, $n DOFs")
    println("mode,ss_s,vv_s,sv_s,solve_s,total_s,ss_rel,vv_rel,sv_rel,demag_rel,u_rel,residual")
    ref=evaluate(:legacy,legacy_vv,legacy_sv)
    for (name,result) in (("legacy",ref),
                           ("ss-only",evaluate(:dispatch,legacy_vv,legacy_sv)),
                           ("all",evaluate(:dispatch,fast_vv,fast_sv)))
        @assert all(isfinite,result.u) && result.residual<1e-10
        @printf("%s,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g\n",name,
            result.tss,result.tvv,result.tsv,result.tsolve,
            result.tss+result.tvv+result.tsv+result.tsolve,
            rel(result.SS,ref.SS),rel(result.VV,ref.VV),rel(result.mixed,ref.mixed),
            rel(result.D,ref.D),rel(result.u,ref.u),result.residual)
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_all()
