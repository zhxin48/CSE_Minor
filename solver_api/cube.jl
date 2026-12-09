module CubeSolver
using LinearAlgebra, SparseArrays
include(joinpath(@__DIR__, "..", "src", "structured_mesh.jl"))

exact(x) = prod(sinpi, x)

function solve_cube(n::Int)
    n in 2:2:16 || throw(ArgumentError("subdivisions must be even and between 2 and 16"))
    nodes, cells = structured_box_mesh(n, n, n; lz=1.0)
    ndof = size(nodes, 1)
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    rhs = zeros(ndof)
    reference_grads = [-1.0 1 0 0; -1.0 0 1 0; -1.0 0 0 1]
    for cell in eachrow(cells)
        coordinates = nodes[cell, :]'
        J = coordinates[:, 2:4] .- coordinates[:, 1]
        volume = abs(det(J))/6
        gradients = J' \ reference_grads
        local_matrix = volume * (gradients' * gradients)
        for i in 1:4, j in 1:4
            push!(rows, cell[i]); push!(cols, cell[j]); push!(vals, local_matrix[i,j])
        end
        for q in 1:4
            bary = fill((5-sqrt(5))/20, 4)
            bary[q] = (5+3sqrt(5))/20
            rhs[cell] += (volume/4 * 3pi^2 * exact(coordinates*bary)) .* bary
        end
    end
    A = sparse(rows, cols, vals, ndof, ndof)
    free = findall(p -> all(t -> 0 < t < 1, p), eachrow(nodes))
    u = zeros(ndof)
    u[free] = A[free,free] \ rhs[free]
    slice_start = (n÷2)*(n+1)^2+1
    slice = reshape(u[slice_start:slice_start+(n+1)^2-1], n+1, n+1)
    return (; x=collect(range(0,1; length=n+1)), slice, ndof, elements=size(cells,1),
            residual=norm((A*u-rhs)[free]),
            max_error=maximum(abs, u .- exact.(eachrow(nodes))))
end
end
