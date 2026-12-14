include("benchmark_solver_ss_modes.jl")
include(joinpath(@__DIR__,"..","volume.jl"))
include("benchmark_semianalytic_small_mesh.jl")
include(joinpath(@__DIR__,"..","mesh.jl"))

function run_report()
    nodes,elements=load_mesh()
    n=3size(nodes,1)
    sample_nodes=[0. 0. 0.;1. 0. 0.;0. 1. 0.;0. 0. 1.]
    sample_cells=reshape([1,2,3,4],1,4)
    hybrid(a,b)=sv_hybrid(a,b,8)
    surface!(A,x,c,part;ss_mode=:legacy,mixed_kernel=nothing)=
        assemble_surface_stiffness!(A,c,x;rtol=1e-3,surface_part=part,
                                     ss_mode,mixed_kernel,progress=false)
    for mode in (:legacy,:dispatch)
        surface!(zeros(12,12),sample_nodes,sample_cells,:ss;ss_mode=mode)
    end
    for kernel in (nothing,hybrid)
        surface!(zeros(12,12),sample_nodes,sample_cells,:mixed;mixed_kernel=kernel)
    end
    assemble_stiffness!(zeros(12,12),sample_cells,sample_nodes;precision=:fast,progress=false)

    VV,Mixed,SS,Mixed8,SSnew,M=(zeros(n,n) for _ in 1:6)
    b=zeros(n)
    local_time=@elapsed begin
        assemble_mass!(M,elements,nodes,100.)
        assemble_load!(b,elements,nodes,1.)
    end
    M\b
    tvv=@elapsed assemble_stiffness!(VV,elements,nodes;precision=:fast,progress=false)
    @printf("VV shared: %.8g s\n",tvv)
    tss=@elapsed surface!(SS,nodes,elements,:ss)
    @printf("SS legacy: %.8g s\n",tss)
    tsv=@elapsed surface!(Mixed,nodes,elements,:mixed)
    @printf("SV legacy: %.8g s\n",tsv)
    tssnew=@elapsed surface!(SSnew,nodes,elements,:ss;ss_mode=:dispatch)
    @printf("SS dispatch: %.8g s\n",tssnew)
    tsvnew=@elapsed surface!(Mixed8,nodes,elements,:mixed;mixed_kernel=hybrid)
    @printf("SV hybrid8: %.8g s\n",tsvnew)

    Dref=VV+Mixed+SS
    uref=(M+Dref)\b
    @printf("SS relative %.8g; SV relative %.8g\n",rel(SSnew,SS),rel(Mixed8,Mixed))
    println("variant,ss_s,sv_s,vv_s,system_and_solve_s,total_s,demag_rel,u_rel,residual")
    for (name,S,T,ss_time,sv_time) in (("legacy",SS,Mixed,tss,tsv),
                                       ("ss-only",SSnew,Mixed,tssnew,tsv),
                                       ("recommended",SSnew,Mixed8,tssnew,tsvnew))
        solve_time=@elapsed begin
            D=VV+S+T
            A=M+D
            u=A\b
        end
        residual=norm(A*u-b)/norm(b)
        @assert isfinite(residual) && residual<1e-10
        @printf("%s,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g\n",
                name,ss_time,sv_time,tvv,solve_time,
                ss_time+sv_time+tvv+local_time+solve_time,rel(D,Dref),rel(u,uref),residual)
    end
end
run_report()
