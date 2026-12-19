// Compares how fast three bases of the same Krylov space lose conditioning as d grows: the raw
// powers r, A r, A^2 r, ..., truncated Arnoldi, and full Arnoldi.

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#include "sgmres/krylov_basis.hpp"
#include "sgmres/linalg.hpp"
#include "sgmres/problems.hpp"

namespace {

void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s <problem> <size> [options]\n"
               "  --k k        truncation depth (default 2)\n"
               "  --shift s    use A + s * I\n",
               argv0);
}

// each column scaled to unit length, which helps nothing once the directions line up.
sgmres::Matrix monomial_basis(const sgmres::SparseMatrix& a, const sgmres::Vector& r,
                              sgmres::Index d) {
  sgmres::Matrix b(r.size(), d);
  b.col(0) = r.normalized();
  for (sgmres::Index j = 1; j < d; ++j) {
    b.col(j) = a * b.col(j - 1);
    b.col(j).normalize();
  }
  return b;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    usage(argv[0]);
    return 2;
  }

  const std::string_view problem = argv[1];
  const sgmres::Index size = std::atol(argv[2]);
  sgmres::Index k = 2;
  double shift = 0.0;

  for (int i = 3; i + 1 < argc; i += 2) {
    const std::string_view flag = argv[i];
    const char* value = argv[i + 1];
    if (flag == "--k") {
      k = std::atol(value);
    } else if (flag == "--shift") {
      shift = std::atof(value);
    } else {
      usage(argv[0]);
      return 2;
    }
  }
  if (argc % 2 == 0 || size <= 0 || k <= 0) {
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
  const sgmres::Vector r = sgmres::random_normal(a.rows(), 1);

  std::printf("kappa_2(B) on %.*s, n = %ld, shift %g, truncation k = %ld\n",
              static_cast<int>(problem.size()), problem.data(), static_cast<long>(a.rows()), shift,
              static_cast<long>(k));
  std::printf("%4s  %12s  %12s  %12s\n", "d", "monomial", "truncated", "full");
  for (sgmres::Index d = 10; d <= 40; d += 10) {
    const double monomial = sgmres::condition_number(monomial_basis(a, r, d));
    const double truncated = sgmres::condition_number(sgmres::truncated_arnoldi(a, r, d, k).b);
    const double full = sgmres::condition_number(sgmres::truncated_arnoldi(a, r, d, d).b);
    std::printf("%4ld  %12.2e  %12.2e  %12.2e\n", static_cast<long>(d), monomial, truncated, full);
  }
  return 0;
}
