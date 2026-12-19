#include "sgmres/sketch.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace sgmres {

Index sketch_rows(Index d) { return 2 * (d + 1); }

Index sketch_nonzeros(Index d) {
  const auto zeta = static_cast<Index>(std::ceil(2.0 * std::log(1.0 + static_cast<double>(d))));
  return std::min(zeta, sketch_rows(d));
}

SketchMatrix sparse_map(Index s, Index n, Index zeta, std::uint64_t seed) {
  using StorageIndex = SketchMatrix::StorageIndex;
  assert(s > 0 && zeta > 0 && zeta <= s);
  assert(zeta * n <= std::numeric_limits<StorageIndex>::max());
  std::mt19937_64 rng(seed);
  std::bernoulli_distribution positive;
  const double value = 1.0 / std::sqrt(static_cast<double>(zeta));

  // a partial Fisher-Yates shuffle picks zeta distinct rows per column. the row array never needs
  // resetting, because shuffling any arrangement of it is just as uniform.
  std::vector<Index> rows(static_cast<std::size_t>(s));
  std::iota(rows.begin(), rows.end(), Index{0});

  // every column holds exactly zeta entries, so the compressed arrays are filled in directly. going
  // through triplets took more than twice as long, most of it spent sorting them.
  SketchMatrix map(s, n);
  map.resizeNonZeros(zeta * n);
  StorageIndex* outer = map.outerIndexPtr();
  StorageIndex* inner = map.innerIndexPtr();
  double* values = map.valuePtr();

  std::vector<std::pair<Index, double>> column(static_cast<std::size_t>(zeta));
  for (Index col = 0; col < n; ++col) {
    for (Index t = 0; t < zeta; ++t) {
      std::uniform_int_distribution<Index> pick(t, s - 1);
      std::swap(rows[t], rows[pick(rng)]);
      column[t] = {rows[t], positive(rng) ? value : -value};
    }
    std::sort(column.begin(), column.end());  // Eigen keeps the rows of a column in order

    const Index start = col * zeta;
    outer[col] = static_cast<StorageIndex>(start);
    for (Index t = 0; t < zeta; ++t) {
      inner[start + t] = static_cast<StorageIndex>(column[t].first);
      values[start + t] = column[t].second;
    }
  }
  outer[n] = static_cast<StorageIndex>(zeta * n);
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
