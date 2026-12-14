include("line.jl")
using .LineSolver

function main(args)
    length(args) == 4 || error("expected cells, left CSV, right CSV, exponent or none")
    cells, left, right, power = args
    exponent = power == "none" ? nothing : parse(Float64, power)
    result = solve_line(parse(Int, cells);
        left=parse.(Float64, split(left, ',')), right=parse.(Float64, split(right, ',')),
        exponent)
    rows = ["[" * join(row, ',') * "]" for row in eachrow(result.u)]
    error_json = isnothing(result.max_error) ? "null" : string(result.max_error)
    reference_json = isnothing(result.reference) ? "null" :
        "[" * join(("[" * join(row, ',') * "]" for row in eachrow(result.reference)), ',') * "]"
    println("{\"x\":[", join(result.x, ','), "],\"values\":[", join(rows, ','),
            "],\"residual\":", result.residual, ",\"max_error\":", error_json,
            ",\"reference\":", reference_json, "}")
end

main(ARGS)
