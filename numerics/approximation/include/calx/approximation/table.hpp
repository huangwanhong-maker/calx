// A function of two variables read from a table on a rectangular grid, by cubics in each variable (decision 0025).
//
// The table's values z(x_i, y_j) and Steffen's slopes along each line of the grid (spline.hpp) define a cubic Hermite
// interpolant, first along y on the two rows that hold x, then along x between them, the x-slopes themselves carried
// along y: the tensor product of two monotone cubics. It passes through every entry, is continuously differentiable,
// and does not overshoot along the grid's lines: a table of opacities has edges, where splines ring. value() answers
// z with its two first derivatives, which a Newton iteration needs.
//
// Entries may be missing (NaN): an argument whose cell touches a missing entry is refused, and holds() says so without
// throwing. Slopes are taken over runs of entries present.
//
// Checks: tests/check_spline.cpp.

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <calx/approximation/spline.hpp>

namespace calx::approximation {

struct TableValue {
  double z = 0, dx = 0, dy = 0;
};

class Table {
 public:
  Table() = default;
  // z[i·ny + j] = z(x_i, y_j)
  Table(std::vector<double> x, std::vector<double> y, std::vector<double> z) : x_(std::move(x)), y_(std::move(y)), z_(std::move(z)) {
    const std::size_t nx = x_.size(), ny = y_.size();
    if (z_.size() != nx * ny) throw std::invalid_argument("calx::approximation::Table: nx·ny entries");
    const double missing = std::nan("");
    zx_.assign(nx * ny, missing);
    zy_.assign(nx * ny, missing);
    zxy_.assign(nx * ny, missing);
    for (std::size_t i = 0; i < nx; i++) line(y_.all(), z_, zy_, i * ny, 1);
    for (std::size_t j = 0; j < ny; j++) line(x_.all(), z_, zx_, j, ny);
    for (std::size_t i = 0; i < nx; i++) line(y_.all(), zx_, zxy_, i * ny, 1);
  }

  bool holds(double x, double y) const {
    if (!(x >= x_.front() && x <= x_.back() && y >= y_.front() && y <= y_.back())) return false;
    const std::size_t i = x_.interval(x), j = y_.interval(y), ny = y_.size();
    for (std::size_t c : {i * ny + j, i * ny + j + 1, (i + 1) * ny + j, (i + 1) * ny + j + 1})
      if (std::isnan(zxy_[c])) return false;
    return true;
  }

  TableValue value(double x, double y) const {
    const std::size_t i = x_.interval(x), j = y_.interval(y), ny = y_.size();
    const double hx = x_[i + 1] - x_[i], hy = y_[j + 1] - y_[j], u = (x - x_[i]) / hx, v = (y - y_[j]) / hy;
    const auto bu = basis(u, hx), bv = basis(v, hy), du = slopes(u, hx), dv = slopes(v, hy);
    TableValue out;
    for (int r = 0; r < 2; r++) {  // the row, then the column, of the cell's four corners
      for (int c = 0; c < 2; c++) {
        const std::size_t k = (i + r) * ny + j + c;
        const double f = z_[k], fx = zx_[k], fy = zy_[k], fxy = zxy_[k];
        out.z += bu[r] * (bv[c] * f + bv[2 + c] * fy) + bu[2 + r] * (bv[c] * fx + bv[2 + c] * fxy);
        out.dx += du[r] * (bv[c] * f + bv[2 + c] * fy) + du[2 + r] * (bv[c] * fx + bv[2 + c] * fxy);
        out.dy += bu[r] * (dv[c] * f + dv[2 + c] * fy) + bu[2 + r] * (dv[c] * fx + dv[2 + c] * fxy);
      }
    }
    if (std::isnan(out.z)) throw std::out_of_range("calx::approximation::Table: a cell with a missing entry");
    return out;
  }
  double operator()(double x, double y) const { return value(x, y).z; }

  const std::vector<double>& x() const { return x_.all(); }
  const std::vector<double>& y() const { return y_.all(); }

 private:
  detail::Nodes x_, y_;
  std::vector<double> z_, zx_, zy_, zxy_;

  // Hermite's basis at u in [0, 1] on a cell of width h: the weights of the two values and of the two slopes.
  static std::array<double, 4> basis(double u, double h) {
    const double a = 1 - u;
    return {a * a * (1 + 2 * u), u * u * (1 + 2 * a), h * a * a * u, -h * u * u * a};
  }
  static std::array<double, 4> slopes(double u, double h) {
    const double a = 1 - u;
    return {-6 * a * u / h, 6 * a * u / h, a * (a - 2 * u), u * (u - 2 * a)};
  }
  // Steffen's slopes of the entries from[start + k·stride] along the nodes, over each run of entries present.
  static void line(const std::vector<double>& nodes, const std::vector<double>& from, std::vector<double>& to, std::size_t start, std::size_t stride) {
    const std::size_t n = nodes.size();
    for (std::size_t a = 0; a < n;) {
      if (std::isnan(from[start + a * stride])) { a++; continue; }
      std::size_t b = a;
      while (b < n && !std::isnan(from[start + b * stride])) b++;
      if (b - a >= 2) {
        std::vector<double> x(nodes.begin() + static_cast<std::ptrdiff_t>(a), nodes.begin() + static_cast<std::ptrdiff_t>(b)), f;
        for (std::size_t k = a; k < b; k++) f.push_back(from[start + k * stride]);
        const std::vector<double> d = monotone_slopes(x, f);
        for (std::size_t k = a; k < b; k++) to[start + k * stride] = d[k - a];
      }
      a = b;
    }
  }
};

}  // namespace calx::approximation
