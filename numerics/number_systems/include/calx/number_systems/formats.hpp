// Floating-point formats narrower than the machine's, emulated in double precision, with rounding to nearest
// (ties to even), toward zero, or stochastic (decision 0023).
//
// A binary format is its precision p (the significand's bits, the implicit bit counted) and its range of exponents
// [e_min, e_max]: its normal numbers are ±m·2^{e−p+1} with 2^{p−1} ≤ m < 2^p and e_min ≤ e ≤ e_max, its subnormal
// numbers ±m·2^{e_min−p+1} with 0 < m < 2^{p−1}, its greatest finite number (2 − 2^{1−p})·2^{e_max} (IEEE 754-2019,
// §3.3). binary16 is (11, −14, 15), bfloat16 (8, −126, 127), binary32 (24, −126, 127) and binary64 (53, −1022, 1023);
// any other is declared. A format may flush its subnormal results to zero.
//
// Rounding a double x to the format. With E = max(⌊log₂|x|⌋, e_min) the quantum at x is q = 2^{E−p+1}, and x/q is
// exact (a power of two). Then:
// - nearest: x/q rounded to the nearest integer, ties to the even one, times q (IEEE 754-2019, §4.3.1); a result
//   above the greatest finite number is ±∞, as IEEE's rounding to nearest gives when |x| ≥ (2 − 2^{−p})·2^{e_max};
// - toward zero: x/q truncated; a result above the greatest finite number is that number;
// - stochastic: x/q = n + φ with n = ⌊x/q⌋ and φ ∈ [0, 1), rounded up to n + 1 with probability φ and down to n
//   otherwise, so that E[round(x)] = x wherever no overflow occurs (Croci et al. 2022, R. Soc. Open Sci. 9, 211631,
//   "mode 1"); a value of the format is left as it is, and a value rounded up past the greatest finite number is ±∞. The uniform comes from the caller's stream
//   (calx::random), so that a run is reproduced from its key, and no state is hidden.
// NaN stays NaN, ±∞ stay, and a zero keeps its sign; a result of zero takes the sign of x.
//
// Operations. An operation of the narrow format is emulated by computing it in double and rounding the result:
// r(a ∘ b). For +, −, ×, ÷ and √ rounded to nearest, this double rounding gives the correctly rounded result of the
// narrow format whenever double's precision 53 is at least 2p + 2 (Figueroa 1995, SIGNUM Newsl. 30(3), 21–26,
// Theorem 1), as it is for binary16, bfloat16 and binary32. For the stochastic mode the double result has itself
// been rounded, which biases the probability of rounding up by at most 2^{−53} of the quantum; for a wider declared
// format (p > 25) the emulation is not exact and says so (`Format::exact_operations`). This is what rpe does for
// Fortran (Dawson and Düben 2017, Geosci. Model Dev. 10, 2221–2230), with the format's range and subnormals kept,
// and stochastic rounding added as Paxton et al. (2022, J. Climate 35, 1215–1229) use it in Lorenz's systems.
//
// A Rounder holds a format, a mode and, for the stochastic mode, a stream; called on a value it rounds it and
// counts the call, so that the number of operations done at reduced precision is counted from the code that does
// them, not declared.
#pragma once

#include <calx/random/stream.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace calx::number_systems {

struct Format {
  std::string name;
  int precision = 53;           // p, the significand's bits with the implicit bit
  int emin = -1022, emax = 1023;  // the least and greatest exponents of normal numbers
  bool subnormals = true;       // false: results below the least normal number are flushed to zero

  // The greatest finite number, the least normal number and the least subnormal number.
  double largest() const { return std::ldexp(2.0 - std::ldexp(1.0, 1 - precision), emax); }
  double least_normal() const { return std::ldexp(1.0, emin); }
  double least_subnormal() const { return std::ldexp(1.0, emin - precision + 1); }
  // The unit roundoff u = 2^{−p}: the greatest relative error of rounding to nearest, in the normal range.
  double unit_roundoff() const { return std::ldexp(1.0, -precision); }
  // Whether +, −, ×, ÷, √ emulated in double and rounded to nearest are correctly rounded (Figueroa 1995).
  bool exact_operations() const { return 2 * precision + 2 <= 53; }

  void validate() const {
    if (precision < 2 || precision > 53) throw std::invalid_argument("Format: a precision of 2 to 53 bits");
    if (emin >= 0 || emax <= 0 || emin < -1022 || emax > 1023) throw std::invalid_argument("Format: exponents with e_min < 0 < e_max within double's range");
    if (emin - precision + 1 < -1074) throw std::invalid_argument("Format: subnormals below double's");
  }
};

inline Format binary16() { return {"binary16", 11, -14, 15, true}; }
inline Format bfloat16() { return {"bfloat16", 8, -126, 127, true}; }
inline Format binary32() { return {"binary32", 24, -126, 127, true}; }
inline Format binary64() { return {"binary64", 53, -1022, 1023, true}; }

enum class Rounding { nearest, toward_zero, stochastic };

namespace detail {

// The quantum's exponent at x: E − p + 1 with E = max(⌊log₂|x|⌋, e_min).
inline int quantum_exponent(double x, const Format& f) {
  int k = 0;
  std::frexp(x, &k);  // |x| = m 2^k with m in [0.5, 1): ⌊log₂|x|⌋ = k − 1
  const int E = std::max(k - 1, f.emin);
  return E - f.precision + 1;
}

inline double finish(double r, double x, const Format& f, Rounding mode) {
  const double big = f.largest();
  if (std::fabs(r) > big) return mode == Rounding::toward_zero ? std::copysign(big, x) : std::copysign(std::numeric_limits<double>::infinity(), x);
  if (!f.subnormals && r != 0 && std::fabs(r) < f.least_normal()) return std::copysign(0.0, x);
  if (r == 0) return std::copysign(0.0, x);
  return r;
}

}  // namespace detail

// x rounded to the format, to nearest or toward zero.
inline double round(double x, const Format& f, Rounding mode = Rounding::nearest) {
  if (mode == Rounding::stochastic) throw std::invalid_argument("round: stochastic rounding needs a stream");
  if (!std::isfinite(x) || x == 0) return x;
  const int qe = detail::quantum_exponent(x, f);
  const double y = std::ldexp(x, -qe);  // exact
  double n;
  if (mode == Rounding::nearest) {
    // By the fraction, exactly, so that the environment's rounding mode plays no part: ties to the even integer.
    const double lo = std::floor(y), frac = y - lo;
    n = frac > 0.5 ? lo + 1 : frac < 0.5 ? lo : (std::fmod(lo, 2.0) == 0 ? lo : lo + 1);
  } else {
    n = std::trunc(y);
  }
  return detail::finish(std::ldexp(n, qe), x, f, mode);
}

// x rounded to the format stochastically, the uniform drawn from the stream.
inline double round(double x, const Format& f, random::Stream& stream) {
  if (!std::isfinite(x) || x == 0) return x;
  const int qe = detail::quantum_exponent(x, f);
  const double y = std::ldexp(x, -qe);
  const double lo = std::floor(y), phi = y - lo;  // exact: y has at most 53 significant bits
  const double n = (phi > 0 && stream.uniform() < phi) ? lo + 1 : lo;
  return detail::finish(std::ldexp(n, qe), x, f, Rounding::stochastic);
}

// A format and a mode, applied to values and counted.
class Rounder {
 public:
  Rounder(Format f, Rounding mode = Rounding::nearest, random::Stream* stream = nullptr) : f_(std::move(f)), mode_(mode), stream_(stream) {
    f_.validate();
    if (mode_ == Rounding::stochastic && !stream_) throw std::invalid_argument("Rounder: stochastic rounding needs a stream");
  }
  double operator()(double x) {
    count_++;
    return mode_ == Rounding::stochastic ? round(x, f_, *stream_) : round(x, f_, mode_);
  }
  const Format& format() const { return f_; }
  Rounding mode() const { return mode_; }
  std::uint64_t count() const { return count_; }
  void reset_count() { count_ = 0; }

 private:
  Format f_;
  Rounding mode_;
  random::Stream* stream_;
  std::uint64_t count_ = 0;
};

}  // namespace calx::number_systems
