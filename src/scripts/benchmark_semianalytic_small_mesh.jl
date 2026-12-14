isdefined(@__MODULE__, :sv_hybrid) || include("benchmark_semianalytic_vv_sv.jl")
include(joinpath(@__DIR__,"..","volume.jl"))
include(joinpath(@__DIR__,"..","mass.jl"))
include(joinpath(@__DIR__,"..","load.jl"))

function node_dofs(ids)
    [3*(i-1)+c for i in ids for c in 1:3]
end

function assemble_trial(nodes,elements,vv_kernel,sv_kernel)
    boundary=boundary_faces(elements,nodes)
    cells=[ntuple(j->nodes[elements[i,j],:],4) for i in axes(elements,1)]
    grads=[vec(basis_grads(t...)) for t in cells]
    cell_dofs=[node_dofs(row) for row in eachrow(elements)]
    VV=zeros(3size(nodes,1),3size(nodes,1))
    mixed=zero(VV)
    vv_time=@elapsed for i in eachindex(cells), j in i:length(cells)
        K=(vv_kernel(cells[i],cells[j])/(4π)).*(grads[i]*grads[j]')
        VV[cell_dofs[i],cell_dofs[j]] .+= K
        i==j || (VV[cell_dofs[j],cell_dofs[i]] .+= K')
    end
    mixed_time=@elapsed for (i,j,k,n) in boundary
        face=(nodes[i,:],nodes[j,:],nodes[k,:])
        dofs=node_dofs((i,j,k))
        for a in eachindex(cells)
            V=sv_kernel(face,cells[a])
            K=-(grads[a]*kron(V,n)')/(4π)
            mixed[cell_dofs[a],dofs] .+= K
            mixed[dofs,cell_dofs[a]] .+= K'
        end
    end
    return (;VV,mixed,vv_time,mixed_time)
end

function assemble_trial_ss(nodes,elements)
    faces=boundary_faces(elements,nodes)
    SS=zeros(3size(nodes,1),3size(nodes,1))
    for i in eachindex(faces),j in i:length(faces)
        u,v,w,n=faces[i]
        p,q,r,m=faces[j]
        a=(nodes[u,:],nodes[v,:],nodes[w,:])
        b=(nodes[p,:],nodes[q,:],nodes[r,:])
        S=i==j ? closed_p1_self(a) : semianalytic_ss(a,b,15)
        i==j && (S=(S+S')/2)
        K=kron(S,n*m')/(4π)
        da,db=node_dofs((u,v,w)),node_dofs((p,q,r))
        SS[da,db] .+= K
        i==j || (SS[db,da] .+= K')
    end
    return SS
end

rel(a,b)=norm(a-b)/norm(b)
function run_mesh()
    nodes=[0. 0. 0.;1. 0. 0.;0. 1. 0.;0. 0. 1.;0. 0. -1.]
    elements=[1 2 3 4;1 3 2 5]
    SS=assemble_trial_ss(nodes,elements)
    A1=zero(SS)
    b=zeros(size(SS,1))
    assemble_mass!(A1,elements,nodes,100.)
    assemble_load!(b,elements,nodes,1.)
    ref=assemble_trial(nodes,elements,
        (a,b)->tet_tet_integral_facets(a,b;rtol=2e-6,atol=1e-10),
        (a,b)->sv_reference(a,b;rtol=2e-6))
    Aref=A1+SS+ref.VV+ref.mixed
    uref=Aref\b
    println("order,vv_ms,mixed_ms,vv_rel,mixed_rel,demag_rel,solution_rel,residual")
    for order in (5,8,15)
        trial()=assemble_trial(nodes,elements,
            (a,b)->vv_hybrid(a,b,order),(a,b)->sv_hybrid(a,b,order))
        x=trial()
        samples=[trial() for _ in 1:5]
        A=A1+SS+x.VV+x.mixed
        u=A\b
        @printf("%d,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g\n",order,
            1000median(getproperty.(samples,:vv_time)),1000median(getproperty.(samples,:mixed_time)),
            rel(x.VV,ref.VV),rel(x.mixed,ref.mixed),
            rel(SS+x.VV+x.mixed,SS+ref.VV+ref.mixed),rel(u,uref),norm(A*u-b)/norm(b))
        order==15 && @assert rel(u,uref)<1e-4
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_mesh()
