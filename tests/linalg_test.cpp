#include "sgmres/linalg.hpp"

#include <cmath>

#include "check.hpp"
#include "sgmres/krylov_basis.hpp"
#include "sgmres/problems.hpp"

namespace {

void diagonal() {
  const sgmres::Matrix m = sgmres::Vector{{1.0, 2.0, 4.0}}.asDiagonal();
  CHECK_NEAR(sgmres::condition_number(m), 4.0, 1e-14);
}

void orthonormal_columns() {
  const sgmres::Matrix random = sgmres::Matrix::Random(200, 10);
  const sgmres::Matrix q = Eigen::HouseholderQR<sgmres::Matrix>(random).householderQ() *
                           sgmres::Matrix::Identity(200, 10);
  CHECK_NEAR(sgmres::condition_number(q), 1.0, 1e-13);
}

// AB from the 8 x 8 example in the talk. its columns are perpendicular with lengths sqrt(9.25)
// and sqrt(10), so kappa_2 is their ratio, 1.0398.
void hand_example() {
  const sgmres::SparseMatrix a = sgmres::tridiagonal(8, -1.0, 3.0, 1.0);
  const auto basis = sgmres::truncated_arnoldi(a, sgmres::Vector::Ones(8), 2, 2);
  CHECK_NEAR(sgmres::condition_number(basis.ab), std::sqrt(10.0 / 9.25), 1e-14);
}

}  // namespace

int main() {
  diagonal();
  orthonormal_columns();
  hand_example();
  return sgmres::test::finish();
}
