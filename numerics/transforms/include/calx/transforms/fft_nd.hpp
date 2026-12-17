// Fourier transforms of arrays in several dimensions, their lines shared out among threads (decision 0025).
//
// The transform of an array a[i₁, …, i_d] (row-major, the last index fastest) is the one-dimensional transform along each
// axis in turn, with the convention of fft.hpp: forward exp(−2πi jk/n), the inverse divided by the number of entries.
// A line of a power of two is done by LineTransform, in radix 2, its twiddle factors computed once and laid
// out in the order they are read; other lengths go to fft.hpp. Lines that are not contiguous are copied out eight at a time, so that each
// cache line fetched is used whole. Lines are independent, so the result is the same on any number of threads.
//
// real_to_half and half_to_real carry a real array to the coefficients k_d = 0 … n_d/2 of its last axis, the others
// following from X_{−k} = conj X_k, by one complex transform of half the length: half the memory and half the time
// (Press et al. 2007, Numerical Recipes, 3rd ed., §12.3.2). The last length must be even.
//
// Checks: tests/check_fft_nd.cpp.

#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

#include <calx/scheduler/parallel_for.hpp>
#include <calx/transforms/fft.hpp>

namespace calx::transforms {

// The transform of one line of length n, its twiddle factors kept.
class LineTransform {
 public:
  explicit LineTransform(std::size_t n) : n_(n) {
    if (n == 0) throw std::invalid_argument("calx::transforms::LineTransform: a length > 0");
    if (!power_of_two(n)) return;
    reversed_.resize(n);
    std::size_t bits = 0;
    while ((std::size_t{1} << bits) < n) bits++;
    for (std::size_t i = 0; i < n; i++) {
      std::size_t r = 0;
      for (std::size_t b = 0; b < bits; b++)
        if (i >> b & 1) r |= std::size_t{1} << (bits - 1 - b);
      reversed_[i] = r;
    }
    for (std::size_t half = 1; half < n; half *= 2)  // the stage that joins blocks of `half`
      for (std::size_t k = 0; k < half; k++) {
        const double t = std::numbers::pi * static_cast<double>(k) / static_cast<double>(half);
        w_.emplace_back(std::cos(t), -std::sin(t));
      }
  }
  std::size_t size() const { return n_; }

  // In place, without the inverse's division.
  void operator()(Complex* a, bool inverse) const {
    if (reversed_.empty()) {
      std::vector<Complex> v(a, a + n_);
      fft(v, inverse);
      const double undo = inverse ? static_cast<double>(n_) : 1.0;
      for (std::size_t i = 0; i < n_; i++) a[i] = v[i] * undo;
      return;
    }
    for (std::size_t i = 0; i < n_; i++)
      if (i < reversed_[i]) std::swap(a[i], a[reversed_[i]]);
    const double sign = inverse ? -1.0 : 1.0;
    std::size_t half = 1;
    for (; half < n_; half *= 2) {
      const Complex* w = &w_[half - 1];
      for (std::size_t i = 0; i < n_; i += 2 * half) {
        double* p = reinterpret_cast<double*>(a + i);
        double* q = reinterpret_cast<double*>(a + i + half);
        for (std::size_t k = 0; k < half; k++) {
          const double wr = w[k].real(), wi = sign * w[k].imag();
          const double xr = q[2 * k] * wr - q[2 * k + 1] * wi, xi = q[2 * k] * wi + q[2 * k + 1] * wr;
          const double ur = p[2 * k], ui = p[2 * k + 1];
          p[2 * k] = ur + xr; p[2 * k + 1] = ui + xi;
          q[2 * k] = ur - xr; q[2 * k + 1] = ui - xi;
        }
      }
    }
  }

 private:
  std::size_t n_ = 0;
  std::vector<std::size_t> reversed_;
  std::vector<Complex> w_;
};

namespace detail {

// One axis of `shape`: n lines of `length` at `stride`, transformed in place.
inline void along(Complex* a, std::size_t total, std::size_t length, std::size_t stride, bool inverse, calx::scheduler::ThreadPool* pool) {
  if (length <= 1) return;
  const LineTransform line(length);
  const std::size_t lines = total / length;
  auto work = [&](std::size_t begin, std::size_t end) {
    if (stride == 1) {
      for (std::size_t l = begin; l < end; l++) line(a + l * length, inverse);
      return;
    }
    constexpr std::size_t together = 8;
    std::vector<Complex> buffer(together * length);
    for (std::size_t l = begin; l < end;) {
      // Line l starts at (l / stride)·stride·length + l mod stride: neighbours in l are neighbours in memory.
      const std::size_t offset = l % stride, take = std::min({together, end - l, stride - offset});
      Complex* start = a + l / stride * stride * length + offset;
      for (std::size_t i = 0; i < length; i++)
        for (std::size_t t = 0; t < take; t++) buffer[t * length + i] = start[i * stride + t];
      for (std::size_t t = 0; t < take; t++) line(&buffer[t * length], inverse);
      for (std::size_t i = 0; i < length; i++)
        for (std::size_t t = 0; t < take; t++) start[i * stride + t] = buffer[t * length + i];
      l += take;
    }
  };
  if (pool && pool->size() > 1) {
    const std::size_t grain = std::max<std::size_t>(8, 16384 / length);
    calx::scheduler::parallel_for(*pool, lines, grain, [&](std::size_t b, std::size_t e, std::size_t) { work(b, e); });
  } else {
    work(0, lines);
  }
}

inline std::size_t product(const std::vector<std::size_t>& shape) {
  std::size_t n = 1;
  for (std::size_t s : shape) n *= s;
  return n;
}

inline void scale(Complex* a, std::size_t n, double by, calx::scheduler::ThreadPool* pool) {
  auto work = [&](std::size_t b, std::size_t e, std::size_t) { for (std::size_t i = b; i < e; i++) a[i] *= by; };
  if (pool && pool->size() > 1) calx::scheduler::parallel_for(*pool, n, 1 << 16, work); else work(0, n, 0);
}

}  // namespace detail

// The transform of a, of the given shape, in place.
inline void fft_nd(std::vector<Complex>& a, const std::vector<std::size_t>& shape, bool inverse = false, calx::scheduler::ThreadPool* pool = nullptr) {
  const std::size_t n = detail::product(shape);
  if (a.size() != n || n == 0) throw std::invalid_argument("calx::transforms::fft_nd: an array of the shape given");
  std::size_t stride = n;
  for (std::size_t length : shape) {
    stride /= length;
    detail::along(a.data(), n, length, stride, inverse, pool);
  }
  if (inverse) detail::scale(a.data(), n, 1.0 / static_cast<double>(n), pool);
}

// The coefficients of a real array with k_d = 0 … n_d/2 on its last axis: shape (n₁, …, n_{d−1}, n_d/2 + 1).
inline std::vector<Complex> real_to_half(const std::vector<double>& x, const std::vector<std::size_t>& shape, calx::scheduler::ThreadPool* pool = nullptr) {
  const std::size_t n = detail::product(shape), last = shape.empty() ? 0 : shape.back(), m = last / 2;
  if (x.size() != n || n == 0 || last % 2) throw std::invalid_argument("calx::transforms::real_to_half: an array of the shape given, its last length even");
  const std::size_t rows = n / last;
  std::vector<Complex> out(rows * (m + 1));
  const LineTransform line(m);
  std::vector<Complex> w(m / 2 + 1);
  for (std::size_t k = 0; k <= m / 2; k++) { const double t = std::numbers::pi * static_cast<double>(k) / static_cast<double>(m); w[k] = {std::cos(t), -std::sin(t)}; }
  auto work = [&](std::size_t b, std::size_t e, std::size_t) {
    for (std::size_t r = b; r < e; r++) {
      Complex* o = &out[r * (m + 1)];
      const double* v = &x[r * last];
      for (std::size_t i = 0; i < m; i++) o[i] = {v[2 * i], v[2 * i + 1]};  // even and odd entries as one complex line
      line(o, false);
      const Complex z0 = o[0];
      o[0] = z0.real() + z0.imag();
      o[m] = z0.real() - z0.imag();
      for (std::size_t k = 1; k <= m / 2; k++) {
        const Complex p = o[k], q = std::conj(o[m - k]), even = 0.5 * (p + q), odd = Complex{0, -0.5} * (p - q) * w[k];
        o[k] = even + odd;
        o[m - k] = std::conj(even - odd);
      }
    }
  };
  if (pool && pool->size() > 1) calx::scheduler::parallel_for(*pool, rows, std::max<std::size_t>(1, 16384 / last), work); else work(0, rows, 0);
  std::size_t stride = out.size();
  for (std::size_t d = 0; d + 1 < shape.size(); d++) {
    stride /= shape[d];
    detail::along(out.data(), out.size(), shape[d], stride, false, pool);
  }
  return out;
}

// The real array of `shape` from its half of the coefficients, which it uses up.
inline std::vector<double> half_to_real(std::vector<Complex> a, const std::vector<std::size_t>& shape, calx::scheduler::ThreadPool* pool = nullptr) {
  const std::size_t n = detail::product(shape), last = shape.empty() ? 0 : shape.back(), m = last / 2;
  if (n == 0 || last % 2 || a.size() != n / last * (m + 1)) throw std::invalid_argument("calx::transforms::half_to_real: half the coefficients of the shape given, its last length even");
  std::size_t stride = a.size();
  for (std::size_t d = 0; d + 1 < shape.size(); d++) {
    stride /= shape[d];
    detail::along(a.data(), a.size(), shape[d], stride, true, pool);
  }
  const std::size_t rows = n / last;
  std::vector<double> x(n);
  const LineTransform line(m);
  std::vector<Complex> w(m / 2 + 1);
  for (std::size_t k = 0; k <= m / 2; k++) { const double t = std::numbers::pi * static_cast<double>(k) / static_cast<double>(m); w[k] = {std::cos(t), std::sin(t)}; }
  const double factor = 1.0 / static_cast<double>(n);
  auto work = [&](std::size_t b, std::size_t e, std::size_t) {
    for (std::size_t r = b; r < e; r++) {
      Complex* o = &a[r * (m + 1)];
      const double first = o[0].real(), top = o[m].real();
      o[0] = {first + top, first - top};
      for (std::size_t k = 1; k <= m / 2; k++) {
        const Complex p = o[k], q = std::conj(o[m - k]), even = p + q, odd = Complex{0, 1} * (p - q) * w[k];
        o[k] = even + odd;
        o[m - k] = std::conj(even - odd);
      }
      line(o, true);
      for (std::size_t i = 0; i < m; i++) { x[r * last + 2 * i] = o[i].real() * factor; x[r * last + 2 * i + 1] = o[i].imag() * factor; }
    }
  };
  if (pool && pool->size() > 1) calx::scheduler::parallel_for(*pool, rows, std::max<std::size_t>(1, 16384 / last), work); else work(0, rows, 0);
  return x;
}

// The integer frequency of index k on an axis of length n: 0, 1, …, then negative from the middle on.
inline double frequency(std::size_t k, std::size_t n) { return k <= n / 2 ? static_cast<double>(k) : static_cast<double>(k) - static_cast<double>(n); }

}  // namespace calx::transforms
