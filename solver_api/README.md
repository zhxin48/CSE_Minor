# Local finite-element solver prototype

From the repository root, with Julia available on PATH:

    python3 -m venv .venv
    .venv/bin/pip install -r solver_api/web/requirements.txt
    .venv/bin/python solver_api/web/manage.py runserver 127.0.0.1:8000

Open http://127.0.0.1:8000. This is a local development configuration.
The page can switch between English and Chinese and displays the submitted
model's equations and available analytical reference.

## API v1

POST /api/v1/line/solve accepts JSON using Django's CSRF token from the home page.
Example body:

    {"cells":32,"left":[0.0,1.0],"right":[0.0,2.0],"kernel_power":-0.5}

The cell count is an integer from 2 to 256. The left/right arrays contain one or
two components and specify the Dirichlet values on [0,1]. Component c has source
c*pi^2*sin(pi*x). Components are independent in this version. Set kernel_power
to null for Poisson or pick an exponent from -0.95 to 2 for the nonlocal
derivative-weighted term with kernel |x-y|^p. The cell-pair endpoint formula
retains the integrable self contribution, including for negative exponents.

The response contains x (nodes), values (node-by-component array), residual
(absolute Euclidean free-DOF residual), reference (same-model analytical nodal
values), and max_error (max nodal error against those values). Reference and
error are available for Poisson and powers 0, 1 and 2, and are null otherwise. Invalid
requests return HTTP 400. Solver failures/timeouts return HTTP 502/504.

The Julia entry point is LineSolver.solve_line. Its CLI adapter emits the same
JSON data and accepts cell count, left CSV, right CSV and exponent or none:

    julia solver_api/line_cli.jl 32 0,1 0,2 -0.5

The GUI and API accept a custom exponent in addition to the GUI presets.

## 3D scalar Poisson

POST /api/v1/cube/solve accepts:

    {"subdivisions":8}

Use an even number of subdivisions per coordinate direction, from 2 to 16.
Each cube is split into six P1 tetrahedra. The problem has zero Dirichlet data
on the unit cube and analytical solution sin(pi*x)*sin(pi*y)*sin(pi*z).
The response contains x (coordinates along either axis of the z=0.5 slice),
slice (rows of fixed y, columns of fixed x), ndof, elements, residual and
max_error. The last two have the same meaning as in the 1D endpoint.

    julia solver_api/cube_cli.jl 8
