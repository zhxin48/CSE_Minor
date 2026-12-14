include("benchmark_ss_near_orders.jl")

function run_policy()
    nodes,elements=load_mesh()
    faces=face_records(nodes,elements)
    all_pairs=[(i,j,classify_pair(faces[i],faces[j],i==j)) for i in eachindex(faces) for j in i:length(faces)]
    near=[(i,j) for (i,j,m) in all_pairs if m===:hybrid15]
    reduced=[(i,j,m===:hybrid15 && isempty(intersect(faces[i].ids,faces[j].ids)) &&
              aabb_ratio(faces[i].points,faces[j].points)>=0.55 ? :hybrid8 : m)
             for (i,j,m) in all_pairs]
    affected=count(k->all_pairs[k][3]!=reduced[k][3],eachindex(all_pairs))
    cache=[outer_samples(f.points,5) for f in faces]
    warm=[first(filter(p->p[3]===m,all_pairs)) for m in unique(last.(all_pairs))]
    assemble_ss(nodes,faces,warm;cache)
    A,ta,sa=assemble_ss(nodes,faces,all_pairs;cache)
    B,tb,sb=assemble_ss(nodes,faces,reduced;cache)
    @printf("downgraded=%d of %d; old_ss_s=%.6g new_ss_s=%.6g ss_rel=%.6g\n",
            affected,length(near),sum(values(ta))+sa,sum(values(tb))+sb,norm(B-A)/norm(A))
    path=joinpath(@__DIR__,"..","..","data","ss_near_orders.csv")
    failures=Tuple{Int,Int}[]
    for line in Iterators.drop(eachline(path),1)
        p=split(line,',')
        (parse(Float64,p[10])>BLOCK_TOL || parse(Float64,p[11])>ENTRY_TOL) || continue
        push!(failures,(parse(Int,p[1]),parse(Int,p[2])))
    end
    counts=zeros(Int,3)
    totals=zeros(3)
    largest=zeros(3)
    largest_entry=zeros(3)
    warm=false
    for (i,j) in failures
        a,b=faces[i].points,faces[j].points
        ref,_=hybrid_adaptive(a,b;rtol=2e-8,atol=1e-14,maxevals=100_000)
        variants=(
           ()->semianalytic_ss(a,b,15),
           ()->hybrid_subdivision(a,b,1,15),
           ()->first(hybrid_adaptive(a,b;rtol=1e-6,atol=1e-14,maxevals=100_000)))
        for (k,f) in enumerate(variants)
            warm || f()
            duration=@elapsed S=f()
            e,m=differences(S,ref)
            counts[k]+=passes((e,m))
            largest[k]=max(largest[k],e)
            largest_entry[k]=max(largest_entry[k],m)
            totals[k]+=duration
        end
        warm=true
    end
    for (k,name) in enumerate(("15","split1-15","adaptive"))
        @printf("hard %s: pass %d/%d, integral_s=%.6g, worst=%.6g, entry=%.6g\n",
                name,counts[k],length(failures),totals[k],largest[k],largest_entry[k])
    end
end
run_policy()
