#include "sgmres/linalg.hpp"

#include <cassert>
#include <limits>

namespace sgmres {

double condition_number(const Matrix& m) {
  assert(m.rows() > 0 && m.cols() > 0);
  const Vector sigma = Eigen::BDCSVD<Matrix>(m).singularValues();
  const double smallest = sigma(sigma.size() - 1);
  if (smallest == 0.0) return std::numeric_limits<double>::infinity();
  return sigma(0) / smallest;
}

}  // namespace sgmres
