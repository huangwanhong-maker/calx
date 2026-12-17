// Checks of calx/transforms/fft_nd.hpp: a line against fft.hpp at powers of two and other lengths; two and three
// dimensions against the defining sum; the inverse undoing the forward; the real transform against the complex one, in one
// to three dimensions, and back; a plane wave in its one coefficient; the same numbers on one thread and on four; the
// time of 128³.

#include <calx/random/stream.hpp>
#include <calx/transforms/fft_nd.hpp>
#include <calx/verification/check.hpp>

#include <chrono>

using namespace calx::transforms;

namespace {
double worst(const std::vector<Complex>& a, const std::vector<Complex>& b) {
  double w = a.size() == b.size() ? 0 : INFINITY, n = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); i++) { w = std::max(w, std::abs(a[i] - b[i])); n = std::max(n, std::abs(b[i])); }
  return w / n;
}
}  // namespace

int main() {
  calx::verification::Suite s;
  calx::random::Stream rng(25, 1, 2, 3);
  auto complex_noise = [&](std::size_t n) { std::vector<Complex> a(n); for (auto& v : a) v = {rng.normal(), rng.normal()}; return a; };
  auto noise = [&](std::size_t n) { std::vector<double> a(n); for (auto& v : a) v = rng.normal(); return a; };
  double w = 0;
  for (std::size_t n : {1, 2, 8, 1024, 15, 97}) {
    const std::vector<Complex> a = complex_noise(n);
    for (bool inverse : {false, true}) {
      std::vector<Complex> p = a, q = a;
      LineTransform line(n);
      line(p.data(), inverse);
      fft(q, inverse);
      if (inverse) for (auto& v : q) v *= static_cast<double>(n);
      w = std::max(w, worst(p, q));
    }
  }
  s.check("a line against fft(), at powers of two and not", w, 1e-14);
  {
    const std::vector<std::size_t> shape{4, 6, 8};
    const std::vector<Complex> a = complex_noise(192);
    std::vector<Complex> b = a, direct(192);
    fft_nd(b, shape);
    for (std::size_t p = 0; p < 4; p++) for (std::size_t q = 0; q < 6; q++) for (std::size_t r = 0; r < 8; r++)
      for (std::size_t i = 0; i < 4; i++) for (std::size_t j = 0; j < 6; j++) for (std::size_t k = 0; k < 8; k++)
        direct[(p * 6 + q) * 8 + r] += a[(i * 6 + j) * 8 + k] * std::polar(1.0, -2 * std::numbers::pi * (p * i / 4.0 + q * j / 6.0 + r * k / 8.0));
    s.check("4 × 6 × 8 against the defining sum", worst(b, direct), 1e-14);
    fft_nd(b, shape, true);
    s.check("and back", worst(b, a), 1e-14);
  }
  for (const std::vector<std::size_t>& shape : {std::vector<std::size_t>{16}, {6}, {9, 10}, {8, 4, 16}, {5, 3, 2}}) {
    std::size_t n = 1;
    for (std::size_t v : shape) n *= v;
    const std::vector<double> x = noise(n);
    std::vector<Complex> full(x.begin(), x.end());
    fft_nd(full, shape);
    const std::vector<Complex> half = real_to_half(x, shape);
    const std::size_t last = shape.back(), m = last / 2;
    double e = 0;
    for (std::size_t r = 0; r < n / last; r++)
      for (std::size_t k = 0; k <= m; k++) e = std::max(e, std::abs(half[r * (m + 1) + k] - full[r * last + k]));
    const std::vector<double> back = half_to_real(half, shape);
    for (std::size_t i = 0; i < n; i++) e = std::max(e, std::fabs(back[i] - x[i]));
    std::string name = "the real transform of";
    for (std::size_t v : shape) name += " " + std::to_string(v);
    s.check(name + ", and back", e, 2e-13);
  }
  {
    const std::vector<std::size_t> shape{16, 16, 16};
    std::vector<Complex> a(4096);
    for (std::size_t i = 0; i < 16; i++) for (std::size_t j = 0; j < 16; j++) for (std::size_t k = 0; k < 16; k++) a[(i * 16 + j) * 16 + k] = std::polar(1.0, 2 * std::numbers::pi * (3.0 * i + 15.0 * j + 5.0 * k) / 16);
    fft_nd(a, shape);
    double rest = 0;
    for (std::size_t i = 0; i < 4096; i++) if (i != (3 * 16 + 15) * 16 + 5) rest = std::max(rest, std::abs(a[i]));
    s.check("a plane wave: its coefficient (3, −1, 5) is n³, the others 0", std::abs(a[(3 * 16 + 15) * 16 + 5] - 4096.0) + rest, 1e-9);
    s.check("the frequency of index 15 of 16 is −1", frequency(15, 16) + 1, 0);
  }
  {
    calx::scheduler::ThreadPool pool(4);
    const std::vector<std::size_t> shape{128, 128, 128};
    const std::vector<double> x = noise(128 * 128 * 128);
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<Complex> a = real_to_half(x, shape, &pool);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const std::vector<Complex> b = real_to_half(x, shape);
    s.require("four threads and one: the same bits", a == b);
    const std::vector<double> y = half_to_real(a, shape, &pool);
    double e = 0;
    for (std::size_t i = 0; i < x.size(); i++) e = std::max(e, std::fabs(x[i] - y[i]));
    s.check("128³ there and back", e, 1e-13);
    s.require("a real 128³ transform in under a second", seconds < 1, std::to_string(seconds) + " s on four threads");
  }
  int refused = 0;
  std::vector<Complex> short_one(3);
  try { fft_nd(short_one, {2, 2}); } catch (const std::invalid_argument&) { refused++; }
  try { (void)real_to_half(std::vector<double>(9), {3, 3}); } catch (const std::invalid_argument&) { refused++; }
  s.require("a wrong shape, an odd last length: refused", refused == 2);
  return s.done();
}
