# sgmres

A C++ implementation of sketched GMRES from Nakatsukasa and Tropp, *Fast and Accurate Randomized
Algorithms for Linear Systems and Eigenvalue Problems*, SIAM J. Matrix Anal. Appl. 45(2), 2024
([arXiv:2111.00113](https://arxiv.org/abs/2111.00113)).

I presented the linear-systems half of the paper to friends. The [slides](https://docs.google.com/presentation/d/1kwKwuFp0f44CgoTUpiEOIHIjKhg2pvIi2IuPbbTLwPc/edit?usp=sharing) and the [recording](https://drive.google.com/file/d/1xj4FvTcFOlwTL1ZIN6z47QcOCVCvMbPj/view?usp=sharing) are both public. Read the supporting blog post [here](https://www.ikehakinyemi.net/blog/sketched-gmres-in-cpp).

It has the test matrices, a restarted GMRES baseline, sGMRES itself and a benchmark that compares
them, with the results below.

## Build

Needs CMake 3.20+, a C++20 compiler and Eigen 3.4.

```sh
# macOS
brew install cmake eigen

# Debian / Ubuntu
sudo apt install cmake g++ libeigen3-dev
```

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Run

```sh
./build/inspect convdiff 300
```

`inspect <problem> [size] [reps]` builds a matrix and times `y = A * x`. Problems are `tridiag`
(the 8 x 8 example from the talk is `tridiag 8`), `laplacian` and `convdiff`. For the grid
problems `size` is the grid side, so `300` gives n = 90,000.

```sh
./build/solve laplacian 200
./build/solve laplacian 200 --method sgmres
```

`solve <problem> <size> [options]` runs restarted GMRES, or sGMRES with `--method sgmres`, on a
random right-hand side and reports iterations, the final relative residual and the time. Run it
with no arguments to see the options.

```sh
./build/basis convdiff 200
```

`basis <problem> <size> [--k k]` prints the condition number of three bases of the same Krylov
space (raw powers of A, truncated Arnoldi and full Arnoldi) for d = 10, 20, 30 and 40.

## Results

`bench <problem> <size>` runs one problem through GMRES(10), GMRES(50), GMRES with a 1000-vector
basis, which never restarts on these problems, and sGMRES with the same 1000-vector limit at k = 2
and k = 4. Every run starts from the same random right-hand side and stops at a relative residual
of 1e-8. With `--out` it also writes each run's residual history, which `scripts/plot.py` turns
into a plot (it needs matplotlib).

```sh
./build/bench laplacian 300 --out results/laplacian-300
./build/bench convdiff 300 --shift 0.5 --out results/convdiff-300
python3 scripts/plot.py results/laplacian-300 docs/laplacian-300.png
python3 scripts/plot.py results/convdiff-300 docs/convdiff-300.png
```

Iterations are products with A. Times are wall clock on one core of an Intel Core i7-1185G7. The plotted
residuals are each method's running estimate, which for sGMRES is the sketched one from line 13 of
Algorithm 1.1 and runs a little low.

### 2D Laplacian, n = 90,000

| method | iterations | cycles | residual | converged | time (s) |
|---|---:|---:|---:|:---:|---:|
| gmres(10) | 23743 | 2375 | 9.999e-09 | yes | 31.88 |
| gmres(50) | 4984 | 100 | 9.985e-09 | yes | 27.50 |
| gmres(1000) | 835 | 1 | 9.786e-09 | yes | 84.93 |
| sgmres(1000), k = 2 | 842 | 2 | 9.891e-09 | yes | 2.94 |
| sgmres(1000), k = 4 | 842 | 2 | 9.891e-09 | yes | 2.97 |

![Residual against products with A on the Laplacian](docs/laplacian-300.png)

On the Laplacian, restarting is expensive. GMRES(10) and GMRES(50) need about 28 and 6 times as
many products with A as GMRES(1000), which never restarts but orthogonalizes each new vector
against all the earlier ones. sGMRES needs 842 products against GMRES(1000)'s 835 and finishes in a
small fraction of the time. k = 4 changes nothing, because for a symmetric A the k = 2 recurrence
is already Lanczos (Section 4.3), and its basis stays well conditioned through the whole first
cycle.

### Convection-diffusion with shift 0.5, n = 90,000

| method | iterations | cycles | residual | converged | time (s) |
|---|---:|---:|---:|:---:|---:|
| gmres(10) | 583 | 59 | 9.063e-09 | yes | 0.79 |
| gmres(50) | 920 | 19 | 9.656e-09 | yes | 4.87 |
| gmres(1000) | 478 | 1 | 9.700e-09 | yes | 27.26 |
| sgmres(1000), k = 2 | 1258 | 8 | 9.834e-09 | yes | 3.85 |
| sgmres(1000), k = 4 | 480 | 2 | 9.400e-09 | yes | 1.73 |

![Residual against products with A on convection-diffusion](docs/convdiff-300.png)

This matrix is nonsymmetric. sGMRES with k = 4 keeps pace with GMRES(1000) again, 480 products
against 478, in a small fraction of the time. With k = 2 the basis loses conditioning quickly, so
the condition check on line 10 cuts every cycle at about 200 columns and it needs more than twice
as many products. GMRES(10) is quick here as well, because restarting costs it little on this
problem, so how much sketching gains depends on the matrix.

## Layout

```
include/sgmres/   public headers
src/              library sources
apps/             command line tools
tests/            ctest executables
scripts/          plotting
docs/             figures for this README
```
