#include "sgmres/sketch.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

namespace sgmres {

Index sketch_rows(Index d) { return 2 * (d + 1); }

Index sketch_nonzeros(Index d) {
  const auto zeta = static_cast<Index>(std::ceil(2.0 * std::log(1.0 + static_cast<double>(d))));
  return std::min(zeta, sketch_rows(d));
}

SketchMatrix sparse_map(Index s, Index n, Index zeta, std::uint64_t seed) {
  assert(s > 0 && zeta > 0 && zeta <= s);
  std::mt19937_64 rng(seed);
  std::bernoulli_distribution positive;
  const double value = 1.0 / std::sqrt(static_cast<double>(zeta));

  // a partial Fisher-Yates shuffle picks zeta distinct rows per column. the row array never needs
  // resetting, because shuffling any arrangement of it is just as uniform.
  std::vector<Index> rows(static_cast<std::size_t>(s));
  std::iota(rows.begin(), rows.end(), Index{0});

  std::vector<Eigen::Triplet<double>> entries;
  entries.reserve(static_cast<std::size_t>(zeta * n));
  for (Index col = 0; col < n; ++col) {
    for (Index t = 0; t < zeta; ++t) {
      std::uniform_int_distribution<Index> pick(t, s - 1);
      std::swap(rows[t], rows[pick(rng)]);
      entries.emplace_back(rows[t], col, positive(rng) ? value : -value);
    }
  }

  SketchMatrix map(s, n);
  map.setFromTriplets(entries.begin(), entries.end());
  return map;
}

double distortion(const SketchMatrix& s, const Matrix& v_basis) {
  const Index n = v_basis.rows();
  const Index p = v_basis.cols();
  const Matrix q = Eigen::HouseholderQR<Matrix>(v_basis).householderQ() * Matrix::Identity(n, p);
  const Vector sigma = Eigen::BDCSVD<Matrix>(s * q).singularValues();
  return std::max(sigma(0) - 1.0, 1.0 - sigma(p - 1));
}

Matrix whiten(const SketchMatrix& s, const Matrix& b) {
  const Index d = b.cols();
  const Eigen::HouseholderQR<Matrix> qr(s * b);
  const auto t = qr.matrixQR().topLeftCorner(d, d).triangularView<Eigen::Upper>();
  return t.solve<Eigen::OnTheRight>(b);  // B T^{-1} by substitution, never forming T^{-1}
}

}  // namespace sgmres