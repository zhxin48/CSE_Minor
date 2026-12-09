import json
import math
import subprocess
from pathlib import Path

from django.http import JsonResponse
from django.shortcuts import render
from django.urls import path
from django.views.decorators.http import require_POST

SOLVER_DIR = Path(__file__).resolve().parents[1]


def home(request):
    return render(request, "index.html")


def run_solver(name, *args):
    try:
        done = subprocess.run(
            ["julia", "--startup-file=no", str(SOLVER_DIR / name), *args],
            capture_output=True, check=True, text=True, timeout=45,
        )
        return JsonResponse(json.loads(done.stdout))
    except subprocess.TimeoutExpired:
        return JsonResponse({"error": "Julia timed out."}, status=504)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return JsonResponse({"error": "Julia could not complete the solve."}, status=502)


@require_POST
def solve(request):
    try:
        body = json.loads(request.body)
        if not isinstance(body, dict):
            raise ValueError("JSON object required")
        n = body["cells"]
        left, right = body["left"], body["right"]
        power = body.get("kernel_power")
        if type(n) is not int or not 2 <= n <= 256:
            raise ValueError("cells must be an integer from 2 to 256")
        if not all(isinstance(v, list) for v in (left, right)):
            raise ValueError("boundary values must be arrays")
        if not len(left) == len(right) in (1, 2):
            raise ValueError("supply one or two matching boundary components")
        if any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 1e6
               for x in left + right):
            raise ValueError("boundary values must be finite and within ±1e6")
        if power is not None and (type(power) not in (int, float) or not -.95 <= power <= 2):
            raise ValueError("kernel_power must be null or a number from -0.95 to 2")
        encode = lambda values: ",".join(map(str, values))
        return run_solver("line_cli.jl", str(n), encode(left), encode(right),
                          "none" if power is None else str(power))
    except (ValueError, KeyError, OverflowError) as error:
        return JsonResponse({"error": str(error)}, status=400)


@require_POST
def solve_cube(request):
    try:
        n = json.loads(request.body)["subdivisions"]
        if type(n) is not int or n not in range(2, 17, 2):
            raise ValueError("subdivisions must be even and between 2 and 16")
    except (ValueError, KeyError, TypeError) as error:
        return JsonResponse({"error": str(error)}, status=400)
    return run_solver("cube_cli.jl", str(n))


urlpatterns = [path("", home), path("api/v1/line/solve", solve),
               path("api/v1/cube/solve", solve_cube)]
