#pragma once

#include "sgmres/types.hpp"

namespace sgmres {

// kappa_2(M), the ratio of the largest to the smallest singular value. infinite when M is exactly
// rank deficient. costs O(rows * cols^2), so call it on tall-skinny or small matrices.
double condition_number(const Matrix& m);

}  // namespace sgmres
