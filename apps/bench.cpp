// Runs one problem through restarted GMRES, GMRES with a long basis and sGMRES with k = 2 and 4,
// and prints a markdown table of how each did. With --out, each run's residual history also goes
// to <dir>/<method>.csv for plotting.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sgmres/gmres.hpp"
#include "sgmres/problems.hpp"
#include "sgmres/sgmres.hpp"
#include "sgmres/stopwatch.hpp"

namespace {

void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s <problem> <size> [options]\n"
               "  --basis d    basis vectors for gmres(d) and sgmres (default 1000)\n"
               "  --tol t      relative residual to stop at (default 1e-8)\n"
               "  --shift s    solve with A + s * I\n"
               "  --out dir    write each residual history to dir/<method>.csv\n",
               argv0);
}

// every method gets the same budget of products with A, whatever its cycle length.
constexpr sgmres::Index kMaxIterations = 50000;

struct Method {
  std::string name;  // as printed in the table
  std::string file;  // history file, without the extension
  bool sketched;
  sgmres::Index basis;  // restart length for gmres, max_basis for sgmres
  sgmres::Index k;      // truncation, sgmres only
};

bool write_history(const std::filesystem::path& path, const std::vector<double>& history) {
  std::ofstream out(path);
  out << "iteration,estimate\n";
  for (std::size_t i = 0; i < history.size(); ++i) out << i + 1 << ',' << history[i] << '\n';
  return static_cast<bool>(out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    usage(argv[0]);
    return 2;
  }

  const std::string_view problem = argv[1];
  const sgmres::Index size = std::atol(argv[2]);
  sgmres::Index basis = 1000;
  double tol = 1e-8;
  double shift = 0.0;
  std::filesystem::path out;

  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string_view flag = argv[i];
    const char* value = argv[i + 1];
    if (flag == "--basis") {
      basis = std::atol(value);
    } else if (flag == "--tol") {
      tol = std::atof(value);
    } else if (flag == "--shift") {
      shift = std::atof(value);
    } else if (flag == "--out") {
      out = value;
    } else {
      usage(argv[0]);
      return 2;
    }
  }
  if (argc % 2 == 0 || size <= 0 || basis <= 0) {
    usage(argv[0]);
    return 2;
  }

  sgmres::SparseMatrix a;
  try {
    a = sgmres::make_problem(problem, size, shift);
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
  if (!out.empty()) std::filesystem::create_directories(out);

  const std::string d = std::to_string(basis);
  const std::vector<Method> methods = {
      {"gmres(10)", "gmres-10", false, 10, 0},
      {"gmres(50)", "gmres-50", false, 50, 0},
      {"gmres(" + d + ")", "gmres-" + d, false, basis, 0},
      {"sgmres(" + d + "), k = 2", "sgmres-" + d + "-k2", true, basis, 2},
      {"sgmres(" + d + "), k = 4", "sgmres-" + d + "-k4", true, basis, 4},
  };

  const sgmres::Vector f = sgmres::random_normal(a.rows(), 1);
  const sgmres::Vector x0 = sgmres::Vector::Zero(a.cols());

  std::printf("%.*s, n = %ld, shift %g, tol %g\n\n", static_cast<int>(problem.size()),
              problem.data(), static_cast<long>(a.rows()), shift, tol);
  std::printf("| method | iterations | cycles | residual | converged | time (s) |\n");
  std::printf("|---|---:|---:|---:|:---:|---:|\n");

  for (const Method& method : methods) {
    const sgmres::Index max_cycles = std::max<sgmres::Index>(1, kMaxIterations / method.basis);
    sgmres::Stopwatch clock;
    sgmres::SolveResult result;
    if (method.sketched) {
      result = sgmres::sgmres(a, f, x0,
                              {.max_basis = method.basis,
                               .truncation = method.k,
                               .max_cycles = max_cycles,
                               .tol = tol});
    } else {
      result =
          sgmres::gmres(a, f, x0, {.restart = method.basis, .max_cycles = max_cycles, .tol = tol});
    }
    const double seconds = clock.seconds();

    std::printf("| %s | %ld | %ld | %.3e | %s | %.2f |\n", method.name.c_str(),
                static_cast<long>(result.iterations), static_cast<long>(result.cycles),
                result.relative_residual, result.converged ? "yes" : "no", seconds);
    std::fflush(stdout);

    const std::filesystem::path history = out / (method.file + ".csv");
    if (!out.empty() && !write_history(history, result.history)) {
      std::fprintf(stderr, "could not write %s\n", history.string().c_str());
      return 1;
    }
  }
  return 0;
}
