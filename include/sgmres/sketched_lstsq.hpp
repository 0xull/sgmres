#pragma once

#include "sgmres/sketch.hpp"
#include "sgmres/types.hpp"

namespace sgmres {

struct SketchedSolution {
  Vector y;                        // minimizes |S (M y - f)|
  double residual_estimate = 0.0;  // |S (M y - f)| at that y
  double condition = 0.0;          // kappa_2 of the triangular factor of S M
};

// Least squares through a sketch, lines 8 to 12 of Algorithm 1.1 with M = A B and f = r. forms
// C = S M and g = S f, factors C = U T, solves T y = U^T g and reports |g - C y|. only the
// product S M touches anything of length n.
SketchedSolution sketched_lstsq(const SketchMatrix& s, const Matrix& m, const Vector& f);

}  // namespace sgmres
