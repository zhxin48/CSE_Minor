include("benchmark_ss_dispatch.jl")
include(joinpath(@__DIR__,"..","stiffness.jl"))
include(joinpath(@__DIR__,"..","mesh.jl"))
include(joinpath(@__DIR__,"..","structured_mesh.jl"))
include("benchmark_semianalytic_small_mesh.jl")

function face_records(nodes,elements)
    records=[(;ids=(i,j,k), points=(nodes[i,:],nodes[j,:],nodes[k,:]), normal=n)
             for (i,j,k,n) in boundary_faces(elements,nodes)]
    return sort!(records;by=f->sort(collect(f.ids)))
end

function classify_pair(a,b,self)
    self && return :self
    ia,ib=a.ids,b.ids
    shared=intersect(ia,ib)
    if length(shared)==2
        pa=only(setdiff(ia,shared))
        pb=only(setdiff(ib,shared))
        va=a.points[findfirst(==(pa),ia)]
        vb=b.points[findfirst(==(pb),ib)]
        x,y=(a.points[findfirst(==(i),ia)] for i in shared)
        scale=max(norm(x-y),norm(va-x),norm(vb-x))
        if abs(dot(a.normal,vb-x))<=1e-12scale
            norm((x-va)+(y-vb))<=1e-12scale && return :parallelogram
            min(aspect_quality(a.points),aspect_quality(b.points))>=0.15 && return :coplanar
        end
    end
    ratio=separation_ratio(a.points,b.points)
    ratio>=3 && return :product5
    ratio>=0.3 && return :hybrid8
    return min(aspect_quality(a.points),aspect_quality(b.points))<0.15 ? :adaptive : :hybrid15
end

function shared_coordinates(a,b)
    ids=intersect(a.ids,b.ids)
    ia=(only(setdiff(a.ids,ids)),ids[1],ids[2])
    ib=(only(setdiff(b.ids,ids)),ids[2],ids[1])
    pa=map(i->findfirst(==(i),a.ids),ia)
    pb=map(i->findfirst(==(i),b.ids),ib)
    return map(i->a.points[i],pa),map(i->b.points[i],pb),collect(pa),collect(pb)
end

function cached_product(a,b)
    S=zeros(3,3)
    for (x,p,w) in a,(y,q,v) in b
        scale=w*v/norm(x-y)
        for j in 1:3,i in 1:3
            S[i,j] += scale*p[i]*q[j]
        end
    end
    return S
end

function dispatched_block(a,b,method)
    x,y=a.points,b.points
    method===:self && return closed_p1_self(x)
    method===:product5 && return product_block(x,y,5)
    method===:hybrid8 && return semianalytic_ss(x,y,8)
    method===:hybrid15 && return semianalytic_ss(x,y,15)
    method===:split15 && return hybrid_subdivision(x,y,1,15)
    method===:adaptive && return first(hybrid_adaptive(x,y;rtol=1e-6,atol=1e-13))
    if method===:parallelogram
        p,_,ia,ib=shared_coordinates(a,b)
        return closed_parallelogram_shared_edge(p)[invperm(ia),invperm(ib)]
    end
    u=(x[2]-x[1])/norm(x[2]-x[1])
    v=cross(cross(x[2]-x[1],x[3]-x[1]),u)
    v/=norm(v)
    project(z)=[dot(z-x[1],u),dot(z-x[1],v)]
    p,q=map(project,x),map(project,y)
    perm=det2(q[2]-q[1],q[3]-q[1])>0 ? (1,2,3) : (1,3,2)
    return direct_coplanar(p,map(i->q[i],perm);boundary=series_boundary)[:,collect(perm)]
end

function assemble_ss(nodes,faces,pairs; audit=false,cache=nothing)
    A=zeros(3size(nodes,1),3size(nodes,1))
    times=Dict{Symbol,Float64}()
    scatter=0.
    for (i,j,method) in pairs
        a,b=faces[i],faces[j]
        start=time_ns()
        S=if audit
            first(hybrid_adaptive(a.points,b.points;rtol=1e-6,atol=1e-13))
        elseif cache!==nothing && method===:product5
            cached_product(cache[i],cache[j])
        else
            dispatched_block(a,b,method)
        end
        times[method]=get(times,method,0.)+(time_ns()-start)/1e9
        start=time_ns()
        i==j && (S=(S+S')/2)
        K=kron(S,a.normal*b.normal')/(4π)
        da=[3(n-1)+c for n in a.ids for c in 1:3]
        db=[3(n-1)+c for n in b.ids for c in 1:3]
        A[da,db] .+= K
        i==j || (A[db,da] .+= K')
        scatter+=(time_ns()-start)/1e9
    end
    return A,times,scatter
end

function mesh_trial(nodes,elements; full_reference=false, compare_coplanar=false, solve=false)
    faces=face_records(nodes,elements)
    classification=@elapsed pairs=[(i,j,classify_pair(faces[i],faces[j],i==j))
                                   for i in eachindex(faces) for j in i:length(faces)]
    println("mesh: $(size(elements,1)) tets, $(length(faces)) faces, $(length(pairs)) pairs")
    @printf("classification %.6f s\n",classification)
    if full_reference
        # Warm the normal scatter and all kernels used in the timed passes.
        warm=[first(filter(p->p[3]===method,pairs)) for method in unique(last.(pairs))]
        assemble_ss(nodes,faces,warm)
        assemble_ss(nodes,faces,warm;audit=true)
    end
    A,times,scatter=assemble_ss(nodes,faces,pairs)
    for method in sort!(collect(keys(times)))
        members=filter(p->p[3]===method,pairs)
        errs=Float64[]
        for k in unique(round.(Int,range(1,length(members);length=min(6,length(members)))))
            i,j,_=members[k]
            S=dispatched_block(faces[i],faces[j],method)
            ref,reported=hybrid_adaptive(faces[i].points,faces[j].points;
                rtol=2e-8,atol=1e-13,maxevals=300_000)
            push!(errs,norm(S-ref)/norm(ref))
            reported/norm(ref)>1e-5 && println("sample reference weak ",(i,j))
        end
        @printf("%s,count=%d,kernel_s=%.6f,samples=%d,worst_rel=%.6g\n",
                method,length(members),times[method],length(errs),maximum(errs))
    end
    @printf("scatter %.6f s, total %.6f s\n",scatter,classification+sum(values(times))+scatter)
    if full_reference
        R,rt,rs=assemble_ss(nodes,faces,pairs;audit=true)
        @printf("full adaptive %.6f s, SS matrix relative difference %.6g\n",
                sum(values(rt))+rs,norm(A-R)/norm(R))
        if compare_coplanar
            alternative=[(i,j,m===:coplanar ? :hybrid15 : m) for (i,j,m) in pairs]
            C,ct,cs=assemble_ss(nodes,faces,alternative)
            @printf("coplanar switched to hybrid15: %.6f s, SS relative difference %.6g\n",
                    sum(values(ct))+cs,norm(C-R)/norm(R))
        else
            C=A
        end
        if solve
            outside=assemble_trial(nodes,elements,(a,b)->vv_hybrid(a,b,8),
                                  (a,b)->sv_hybrid(a,b,8))
            M=zero(R)
            b=zeros(size(R,1))
            assemble_mass!(M,elements,nodes,100.)
            assemble_load!(b,elements,nodes,1.)
            common=M+outside.VV+outside.mixed
            u=(common+R)\b
            @printf("solution relative: closed dispatch %.6g; relaxed dispatch %.6g\n",
                    norm((common+A)\b-u)/norm(u),norm((common+C)\b-u)/norm(u))
        end
    end
end

function main_mesh_dispatch()
    if ARGS==["--cache"]
        nodes,elements=load_mesh()
        faces=face_records(nodes,elements)
        pairs=[(i,j,:product5) for i in eachindex(faces) for j in i+1:length(faces)
               if classify_pair(faces[i],faces[j],false)===:product5]
        cache_time=@elapsed cache=[outer_samples(f.points,5) for f in faces]
        assemble_ss(nodes,faces,pairs[1:3])
        assemble_ss(nodes,faces,pairs[1:3];cache)
        baseline,bt,bs=assemble_ss(nodes,faces,pairs)
        reused,rt,rs=assemble_ss(nodes,faces,pairs;cache)
        @printf("cached %d pairs: setup %.6f s, original integral %.6f s, cached integral %.6f s, scatter %.6f / %.6f s, matrix relative difference %.6g\n",
                length(pairs),cache_time,sum(values(bt)),sum(values(rt)),bs,rs,norm(reused-baseline)/norm(baseline))
        return
    end
    mesh_trial(structured_box_mesh(1,1,1)...;full_reference=true)
    mesh_trial(load_mesh()...;full_reference=true,compare_coplanar=true,solve=true)
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && main_mesh_dispatch()
