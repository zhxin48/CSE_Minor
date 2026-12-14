include("cube.jl")

result = CubeSolver.solve_cube(parse(Int, only(ARGS)))
rows = ["[" * join(col, ',') * "]" for col in eachcol(result.slice)]
println("{\"x\":[", join(result.x, ','), "],\"slice\":[", join(rows, ','),
        "],\"ndof\":", result.ndof, ",\"elements\":", result.elements,
        ",\"residual\":", result.residual, ",\"max_error\":", result.max_error, "}")
