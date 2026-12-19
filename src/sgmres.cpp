#include "sgmres/sgmres.hpp"

#include <cassert>
#include <cmath>

#include "sgmres/krylov_basis.hpp"
#include "sgmres/sketch.hpp"

namespace sgmres {

SolveResult sgmres(const SparseMatrix& a, const Vector& f, const Vector& x0,
                   const SgmresOptions& options) {
  assert(options.max_basis > 0 && options.truncation > 0);
  const Index n = a.rows();
  const Index d = options.max_basis;
  const Index s = sketch_rows(d);
  const Index zeta = sketch_nonzeros(d);
  const double f_norm = f.norm();

  SolveResult result;
  result.x = x0;
  if (f_norm == 0.0) {
    result.x.setZero();
    result.converged = true;
    return result;
  }
  const double target = options.tol * f_norm;

  Matrix b(n, d);
  Vector m(n);  // A * b_j for the newest column only, the older ones are never needed again
  // C = S A B, brought to upper triangular form by one Householder reflection per column as the
  // columns arrive, much as GMRES rotates H. T sits on and above the diagonal, the reflections
  // below it. g = S r gets the same reflections.
  Matrix c(s, d);
  Vector tau(d);
  Vector g(s);
  double work = 0.0;

  Vector r = f - a * result.x;
  double r_norm = r.norm();

  while (r_norm > target && result.cycles < options.max_cycles) {
    // lines 2 and 3.
    const SketchMatrix sketch = sparse_map(s, n, zeta, options.seed + result.cycles);
    g = sketch * r;
    b.col(0) = r / r_norm;

    // ||T||_F^2 and ||T^{-1}||_F^2. ||T||_F ||T^{-1}||_F bounds kappa_2(T) from above and costs
    // O(j^2) per column to keep current, where an SVD would cost O(j^3).
    double t_norm2 = 0.0;
    double t_inv_norm2 = 0.0;
    Index cols = 0;  // columns of B the cycle keeps

    for (Index j = 0; j < d; ++j) {
      // lines 4 to 9 for one column: extend B, form the new column of A B and sketch it, then fold
      // it into the factorization with the reflections so far plus one new one.
      if (j > 0 && !truncated_arnoldi_step(b, m, j, options.truncation)) break;
      m.noalias() = a * b.col(j);
      ++result.iterations;

      c.col(j) = sketch * m;
      for (Index i = 0; i < j; ++i) {
        c.col(j).tail(s - i).applyHouseholderOnTheLeft(c.col(i).tail(s - i - 1), tau(i), &work);
      }
      double beta = 0.0;
      c.col(j).tail(s - j).makeHouseholderInPlace(tau(j), beta);
      c(j, j) = beta;

      // lines 10 and 11. a column that would push kappa_2(T) past the limit is dropped and the
      // cycle ends, so the next one restarts from the solution so far. T gains the column
      // (t, beta), and the new last column of T^{-1} is (-T^{-1} t, 1) / beta.
      const auto t = c.col(j).head(j);
      const Vector z = c.topLeftCorner(j, j).triangularView<Eigen::Upper>().solve(t);
      const double next_t_norm2 = t_norm2 + t.squaredNorm() + beta * beta;
      const double next_t_inv_norm2 = t_inv_norm2 + (z.squaredNorm() + 1.0) / (beta * beta);
      const double kappa = std::sqrt(next_t_norm2 * next_t_inv_norm2);
      const bool keep = beta != 0.0 && kappa <= options.max_condition;
      if (keep) {
        t_norm2 = next_t_norm2;
        t_inv_norm2 = next_t_inv_norm2;
        g.tail(s - j).applyHouseholderOnTheLeft(c.col(j).tail(s - j - 1), tau(j), &work);
        cols = j + 1;
      }

      // line 13. below row cols, g holds the part of S r that S A B cannot reach.
      const double estimate = g.tail(s - cols).norm();
      result.history.push_back(estimate / f_norm);
      if (!keep || estimate <= target) break;
    }

    // lines 12 and 14. line 14 as printed multiplies y by [m_1, ..., m_j], but the basis is meant,
    // as in Section 3.3.
    const Vector y = c.topLeftCorner(cols, cols).triangularView<Eigen::Upper>().solve(g.head(cols));
    result.x.noalias() += b.leftCols(cols) * y;

    r = f - a * result.x;
    r_norm = r.norm();
    ++result.cycles;
  }

  result.relative_residual = r_norm / f_norm;
  result.converged = r_norm <= target;
  return result;
}

}  // namespace sgmres
