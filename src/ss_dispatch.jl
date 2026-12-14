module SSDispatch

# Shared experimental kernels. Their standalone benchmark entry points are guarded.
include("scripts/benchmark_ss_dispatch.jl")
include("scripts/benchmark_semianalytic_vv_sv.jl")

# Evaluate the mixed vector with the benchmarked order-eight outer rule.
# 用 8 阶外层规则计算混合项向量，包含 Euler 降维的 1/2 系数。
mixed_order8(face, tet) = sv_hybrid(face, tet, 8)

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

const VERTEX_INDICATOR_LIMIT = 128.50662799322612

function cached_face_samples(face,rule)
    a,b,c=face
    e,f=b-a,c-a
    jac=norm(cross(e,f))
    return [(a+p[1]*e+p[2]*f,[1-p[1]-p[2],p[1],p[2]],jac*w)
            for (p,w) in zip(Ferrite.getpoints(rule),Ferrite.getweights(rule))]
end

function pair_evaluator(face_nodes, face_coords, face_normals, mode)
    mode in (:dispatch, :audited) || throw(ArgumentError("unsupported SS mode: $mode"))
    # Canonicalise vertex and pair order before applying asymmetric quadrature.
    # 统一顶点和面元对的顺序，使不同装配后端采用同一内外层积分。
    faces = [begin
        order = sortperm(collect(ids))
        canonical_ids = ntuple(i -> ids[order[i]], 3)
        canonical_points = ntuple(i -> points[order[i]], 3)
        (; ids=canonical_ids, points=canonical_points, normal, restore=invperm(order))
    end for (ids, points, normal) in zip(face_nodes, face_coords, face_normals)]
    rule=QuadratureRule{RefTriangle}(5)
    cache = [cached_face_samples(face.points,rule) for face in faces]
    function evaluate(i, j)
        a,b = faces[i],faces[j]
        method = classify_pair(a,b,i==j)
        method === :product5 && return cached_product(cache[i],cache[j])
        S = dispatched_block(a,b,method)
        if mode === :audited && method === :hybrid15 && length(intersect(a.ids,b.ids)) == 1
            Q = semianalytic_ss(a.points,b.points,8)
            delta = Q-S
            score = max(norm(delta)/(norm(S)*1e-6), maximum(abs,delta ./ S)/2e-6)
            if score >= VERTEX_INDICATOR_LIMIT || !isfinite(score)
                return hybrid_subdivision(a.points,b.points,1,15)
            end
        end
        return S
    end
    return function (i, j)
        a, b = faces[i], faces[j]
        S = isless(b.ids, a.ids) ? transpose(evaluate(j, i)) : evaluate(i, j)
        return S[a.restore, b.restore]
    end
end

end
