include("benchmark_coplanar_decision.jl")

# On s=r*edge the overlap vertices are affine in r. Integrate the resulting
# degree-four polynomial in r directly using the Euler factors 1/(k+1).
function radial_density!(samples,row,records,sx,sy,A,B,flux)
    ax,ay=records[1][1]
    dx,dy=vertex_at((zeros(2),records[1][2]),sx,sy)
    for k in 2:length(records)-1
        bp,bM=records[k]
        cp,cM=records[k+1]
        bx,by=bp
        cx,cy=cp
        ex,ey=bM*[sx,sy]
        fx,fy=cM*[sx,sy]
        ux,uy=bx-ax,by-ay
        vx,vy=cx-ax,cy-ay
        dux,duy=ex-dx,ey-dy
        dvx,dvy=fx-dx,fy-dy
        j0=ux*vy-uy*vx
        j1=ux*dvy-uy*dvx+dux*vy-duy*vx
        j2=dux*dvy-duy*dvx
        # Integrals of the signed Jacobian times r^0, r^1 and r^2.
        w0=flux/6*(j0+j1/2+j2/3)
        w1=flux/6*(j0/2+j1/3+j2/4)
        w2=flux/6*(j0/3+j1/4+j2/5)
        for (u,v,w) in ((4,1,1),(1,4,1),(1,1,4))
            x=(u*ax+v*bx+w*cx)/6
            y=(u*ay+v*by+w*cy)/6
            tx=(u*dx+v*ex+w*fx)/6
            ty=(u*dy+v*ey+w*fy)/6
            for j in 1:3
                q0=B[j,1]+B[j,2]*x+B[j,3]*y
                q1=B[j,2]*(tx-sx)+B[j,3]*(ty-sy)
                for i in 1:3
                    p0=A[i,1]+A[i,2]*x+A[i,3]*y
                    p1=A[i,2]*tx+A[i,3]*ty
                    samples[row,i+3*(j-1)] += w0*p0*q0+w1*(p0*q1+p1*q0)+w2*p1*q1
                end
            end
        end
    end
end

function direct_boundary(a,b,regions)
    A,B=bary_map(a),bary_map(b)
    result=zeros(9)
    for (cell,records) in regions,i in eachindex(cell)
        p,q=cell[i],cell[mod1(i+1,length(cell))]
        flux=det2(p,q)
        abs(flux)>1e-12 && norm(q-p)>1e-10 || continue
        samples=zeros(5,9)
        for (j,t) in enumerate(POLY_POINTS)
            radial_density!(samples,j,records,(1-t)*p[1]+t*q[1],
                            (1-t)*p[2]+t*q[2],A,B,flux)
        end
        # The angular polynomial is still reconstructed at five fixed points.
        result += samples'*(POLY_INV'*stable_boundary_moments(p,q))
    end
    return reshape(result,3,3)
end

# Assemble angular coefficients without sampling the polynomial. Each
# vertex velocity is affine in t on an edge; the signed fan Jacobian has
# radial coefficients of angular degrees 0, 1 and 2, respectively.
function angular_coefficients!(C,records,p,q,A,B,flux)
    edge=q-p
    a,Ma=records[1]
    for k in 2:length(records)-1
        b,Mb=records[k]
        c,Mc=records[k+1]
        u,v=b-a,c-a
        U,V=Mb-Ma,Mc-Ma
        up,ud=U*p,U*edge
        vp,vd=V*p,V*edge
        jac0=(det2(u,v),)
        jac1=(det2(up,v)+det2(u,vp),det2(ud,v)+det2(u,vd))
        jac2=(det2(up,vp),det2(up,vd)+det2(ud,vp),det2(ud,vd))
        for (l,m,n) in ((4,1,1),(1,4,1),(1,1,4))
            x=(l*a+m*b+n*c)/6
            M=(l*Ma+m*Mb+n*Mc)/6
            xp,xd=M*p,M*edge
            phi=A*[1.;x]
            psi=B*[1.;x]
            pp=A*[0.;xp]
            pd=A*[0.;xd]
            qp=B*[0.;xp-p]
            qd=B*[0.;xd-edge]
            for j in 1:3,i in 1:3
                col=i+3*(j-1)
                terms=(
                    (phi[i]*psi[j],),
                    (pp[i]*psi[j]+phi[i]*qp[j],pd[i]*psi[j]+phi[i]*qd[j]),
                    (pp[i]*qp[j],pp[i]*qd[j]+pd[i]*qp[j],pd[i]*qd[j]),
                )
                for (r,J) in enumerate((jac0,jac1,jac2)),(s,T) in enumerate(terms)
                    factor=flux/(6*(r+s-1))
                    for (l,jv) in enumerate(J),(m,tv) in enumerate(T)
                        C[l+m-1,col]+=factor*jv*tv
                    end
                end
            end
        end
    end
end

function analytic_boundary(a,b,regions)
    A,B=bary_map(a),bary_map(b)
    result=zeros(9)
    C=zeros(5,9)
    for (cell,records) in regions,i in eachindex(cell)
        p,q=cell[i],cell[mod1(i+1,length(cell))]
        flux=det2(p,q)
        abs(flux)>1e-12 && norm(q-p)>1e-10 || continue
        fill!(C,0)
        angular_coefficients!(C,records,p,q,A,B,flux)
        result += C'*stable_boundary_moments(p,q)
    end
    return reshape(result,3,3)
end

function stable_boundary_moments(p,q)
    if norm(q-p) < 0.1max(norm(p),norm(q))
        return setprecision(BigFloat,128) do
            Float64.(boundary_moments(BigFloat.([p;0.]),BigFloat.([q;0.])))
        end
    end
    return boundary_moments([p;0.],[q;0.])
end

function direct_coplanar(a,b; boundary=direct_boundary,geometry_tol=1e-10)
    # Normalize around the first vertex and use the exact cubic scaling law.
    origin=a[1]
    scale=max(maximum(norm(x-y) for x in a for y in a),
              maximum(norm(x-y) for x in b for y in b))
    an,bn=map(x->(x-origin)/scale,a),map(x->(x-origin)/scale,b)
    return scale^3 .* boundary(an,bn,prepare_polynomials(an,bn;geometry_tol))
end

function run_coefficients()
    a=([0.,0.],[1.,0.],[0.,1.])
    embed(t)=map(p->[p;0.],t)
    println("case,relative_reference,relative_previous,reciprocity,scale_check,previous_ms,direct_ms,analytic_ms,analytic_relative_reference")
    for (name,v) in (("square",[1.,1.]),("asymmetric",[1.4,0.8]),
                     ("slender",[0.62,0.43]),("offset-slender",[0.85,0.16]),
                     ("thin-1e-3",[0.47,0.531]),("thin-1e-5",[0.47,0.53001]))
        b=([0.,1.],[1.,0.],v)
        previous()=evaluate_boundary(prepare_boundary(a,b,prepare_polynomials(a,b)))
        direct()=direct_coplanar(a,b)
        analytic()=direct_coplanar(a,b;boundary=analytic_boundary)
        S=direct()
        ref,_=hybrid_adaptive(embed(a),embed(b);rtol=2e-8,atol=1e-13)
        error=norm(S-ref)/norm(ref)
        reciprocal=norm(S-direct_coplanar(b,a)')/norm(S)
        scaleperror=maximum(norm(S-direct_coplanar(map(x->s*x,a),map(x->s*x,b))/s^3)/norm(S)
                           for s in (1e-5,1e5))
        @printf("%s,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g,%.8g\n",name,error,
                norm(S-previous())/norm(S),reciprocal,scaleperror,sample(previous),sample(direct),
                sample(analytic),norm(analytic()-ref)/norm(ref))
    end
end
abspath(PROGRAM_FILE)==abspath(@__FILE__) && run_coefficients()
