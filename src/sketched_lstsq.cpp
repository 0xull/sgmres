#include "sgmres/sketched_lstsq.hpp"

#include "sgmres/linalg.hpp"

namespace sgmres {

SketchedSolution sketched_lstsq(const SketchMatrix& s, const Matrix& m, const Vector& f) {
  const Matrix c = s * m;
  const Vector g = s * f;

  // column pivoting keeps the solve sane when C is close to rank deficient, which is exactly the
  // case the condition number is there to flag.
  const Eigen::ColPivHouseholderQR<Matrix> qr(c);
  const Index d = c.cols();

  SketchedSolution solution;
  solution.y = qr.solve(g);
  solution.residual_estimate = (g - c * solution.y).norm();
  solution.condition =
      condition_number(qr.matrixR().topLeftCorner(d, d).triangularView<Eigen::Upper>());
  return solution;
}

}  // namespace sgmres
