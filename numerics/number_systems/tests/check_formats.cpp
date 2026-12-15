// Checks of calx/number_systems/formats.hpp (decision 0023).
//
// - binary16, exhaustively: every one of its finite values is left as it is; every midpoint between neighbours
//   rounds to the neighbour whose significand is even, and the doubles just beside it to the nearer neighbour; the
//   midpoint above the greatest finite number (65520) rounds to infinity and the double below it to 65504.
// - Known values: 1/3 in binary16 is 0.333251953125 and in bfloat16 0.333984375; the formats' greatest, least normal
//   and least subnormal numbers.
// - binary32 against the machine's own conversion of a double to float (rounding to nearest, ties to even) on a
//   million doubles spread over its whole range, subnormals included; overflow to infinity by IEEE's rule.
// - Figueroa's theorem, used by the emulation: a float +, −, ×, ÷ or √ done by the machine equals the double result
//   rounded to binary32, on 200,000 random pairs.
// - Rounding toward zero, and a format that flushes its subnormal results.
// - Stochastic rounding: the result is one of the two neighbours, rounded away from zero with probability equal to
//   the fraction of the quantum, unbiased in mean, deterministic by its stream's key; a value of the format is left as
//   it is. A sum of 10,000 terms of 10⁻⁴ in binary16 stagnates when rounded to nearest and comes near 1 when rounded
//   stochastically (the effect Paxton et al. 2022 and Croci et al. 2022 describe).
// - A Rounder counts the values it rounds; binary64 leaves every double as it is.

#include <calx/number_systems/formats.hpp>
#include <calx/random/stream.hpp>
#include <calx/verification/check.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace calx::number_systems;
using calx::random::Stream;

namespace {

// The value of a binary16 bit pattern, or NaN for its infinities and NaNs.
double half_value(std::uint16_t h) {
  const int sign = h >> 15, exponent = (h >> 10) & 31, mantissa = h & 1023;
  if (exponent == 31) return std::numeric_limits<double>::quiet_NaN();
  const double magnitude = exponent == 0 ? std::ldexp(mantissa, -24) : std::ldexp(1024 + mantissa, exponent - 25);
  return sign ? -magnitude : magnitude;
}

}  // namespace

int main() {
  calx::verification::Suite s;
  const Format h = binary16(), bf = bfloat16(), f32 = binary32(), f64 = binary64();

  // ---- the formats ----
  s.check("binary16's greatest finite number is 65504", h.largest() - 65504, 0);
  s.check("its least normal number is 2^-14", h.least_normal() - std::ldexp(1.0, -14), 0);
  s.check("its least subnormal number is 2^-24", h.least_subnormal() - std::ldexp(1.0, -24), 0);
  s.check("its unit roundoff is 2^-11", h.unit_roundoff() - std::ldexp(1.0, -11), 0);
  s.check("bfloat16's greatest finite number is 3.3895313892515355e38, relative", bf.largest() / 3.3895313892515355e38 - 1, 1e-16);
  s.check("binary32's greatest is FLT_MAX", f32.largest() - static_cast<double>(std::numeric_limits<float>::max()), 0);
  s.require("operations emulated in double are correctly rounded for binary16, bfloat16 and binary32, not binary64",
            h.exact_operations() && bf.exact_operations() && f32.exact_operations() && !f64.exact_operations());

  // ---- binary16, exhaustively ----
  {
    std::vector<double> values;  // the positive finite values, increasing
    std::size_t fixed_failures = 0, finite = 0;
    for (std::uint32_t b = 0; b < 65536; b++) {
      const double v = half_value(static_cast<std::uint16_t>(b));
      if (std::isnan(v)) continue;
      finite++;
      if (round(v, h) != v || std::signbit(round(v, h)) != std::signbit(v)) fixed_failures++;
      if (b < 32768 && v > 0) values.push_back(v);
    }
    s.require("every finite binary16 value, of both signs, is left as it is (63,488 values)", fixed_failures == 0 && finite == 63488,
              std::to_string(fixed_failures) + " failures of " + std::to_string(finite));
    std::size_t ties = 0, beside = 0;
    for (std::size_t k = 0; k + 1 < values.size(); k++) {
      const double a = values[k], b = values[k + 1], mid = 0.5 * (a + b);
      // values[k] has bit pattern k + 1 (the patterns increase with the values): even significand when k + 1 is even.
      const double even = ((k + 1) % 2 == 0) ? a : b;
      if (round(mid, h) != even) ties++;
      if (round(std::nextafter(mid, 0.0), h) != a || round(std::nextafter(mid, 1e9), h) != b) beside++;
      if (round(-mid, h) != -even) ties++;
    }
    s.require("every midpoint between neighbours rounds to the even neighbour, of either sign", ties == 0, std::to_string(ties));
    s.require("and the doubles just below and above it to the nearer neighbour", beside == 0, std::to_string(beside));
    s.require("65520, the midpoint above the greatest, rounds to infinity", std::isinf(round(65520.0, h)) && round(-65520.0, h) < 0);
    s.check("the double just below it rounds to 65504", round(std::nextafter(65520.0, 0.0), h) - 65504, 0);
  }
  s.check("1/3 in binary16 is 0.333251953125", round(1.0 / 3, h) - 0.333251953125, 0);
  s.check("1/3 in bfloat16 is 0.333984375", round(1.0 / 3, bf) - 0.333984375, 0);
  s.check("2^-25 rounds to 0 in binary16 (a tie, to the even zero)", round(std::ldexp(1.0, -25), h), 0);
  s.check("3 x 2^-25 rounds to 2^-23 (a tie between 2^-24 and 2^-23)", round(3 * std::ldexp(1.0, -25), h) - std::ldexp(1.0, -23), 0);
  s.require("a zero keeps its sign, and a negative value that rounds to zero is -0", std::signbit(round(-0.0, h)) && std::signbit(round(-std::ldexp(1.0, -26), h)));

  // ---- binary32 against the machine ----
  {
    Stream st(20261213, 1, 0, 0);
    std::size_t mismatches = 0;
    for (int i = 0; i < 1000000; i++) {
      const double x = (st.uniform() < 0.5 ? -1 : 1) * std::ldexp(1 + st.uniform(), static_cast<int>(st.below(280)) - 152);
      if (std::fabs(x) > static_cast<double>(std::numeric_limits<float>::max())) continue;  // the conversion is undefined there
      volatile float m = static_cast<float>(x);
      if (round(x, f32) != static_cast<double>(m)) mismatches++;
    }
    s.require("binary32 equals the machine's conversion of a double on a million values over its whole range", mismatches == 0, std::to_string(mismatches));
    const double above = std::ldexp(2.0 - std::ldexp(1.0, -24), 127);  // (2 − 2^{−p}) 2^{e_max}: the overflow threshold
    s.require("a double at IEEE's threshold of overflow rounds to infinity, and the one below it to FLT_MAX",
              std::isinf(round(above, f32)) && round(std::nextafter(above, 0.0), f32) == f32.largest());
  }

  // ---- Figueroa's theorem ----
  {
    Stream st(20261213, 2, 0, 0);
    std::size_t bad = 0;
    for (int i = 0; i < 200000; i++) {
      volatile float a = static_cast<float>(std::ldexp(st.uniform() - 0.5, static_cast<int>(st.below(40)) - 20));
      volatile float b = static_cast<float>(std::ldexp(st.uniform() + 0.01, static_cast<int>(st.below(40)) - 20));
      const double A = a, B = b;
      volatile float sum = a + b, difference = a - b, product = a * b, quotient = a / b, root = std::sqrt(b);
      if (round(A + B, f32) != sum || round(A - B, f32) != difference || round(A * B, f32) != product || round(A / B, f32) != quotient ||
          round(std::sqrt(B), f32) != root)
        bad++;
    }
    s.require("float +, -, x, / and sqrt equal the double result rounded to binary32 on 200,000 pairs (Figueroa 1995)", bad == 0, std::to_string(bad));
  }

  // ---- toward zero, and flushing ----
  {
    const double u = std::ldexp(1.0, -10);  // binary16's quantum at 1
    s.check("toward zero, 1 + 0.9 quantum gives 1", round(1 + 0.9 * u, h, Rounding::toward_zero) - 1, 0);
    s.check("and -(1 + 0.9 quantum) gives -1", round(-(1 + 0.9 * u), h, Rounding::toward_zero) + 1, 0);
    s.check("toward zero, a value past the greatest gives the greatest", round(1e6, h, Rounding::toward_zero) - 65504, 0);
    Format flush = h;
    flush.subnormals = false;
    s.require("a format that flushes its subnormals gives 0 for 2^-20, and keeps 2^-14", round(std::ldexp(1.0, -20), flush) == 0 && round(std::ldexp(1.0, -14), flush) == std::ldexp(1.0, -14));
  }

  // ---- stochastic rounding ----
  {
    const double u = std::ldexp(1.0, -10), x = 1 + 0.3 * u;
    Stream st(20261213, 3, 0, 0);
    const int draws = 200000;
    int up = 0, other = 0;
    double sum = 0;
    for (int i = 0; i < draws; i++) {
      const double r = round(x, h, st);
      if (r == 1 + u) up++;
      else if (r != 1) other++;
      sum += r;
    }
    const double share = static_cast<double>(up) / draws;
    s.require("stochastic rounding gives one of the two neighbours", other == 0);
    s.check("and the upper with probability 0.3, in standard errors", (share - 0.3) / std::sqrt(0.3 * 0.7 / draws), 4);
    s.check("so its mean is the value itself, relative to the quantum, in standard errors", (sum / draws - x) / (u * std::sqrt(0.3 * 0.7 / draws)), 4);
    int away = 0;
    for (int i = 0; i < draws; i++) away += round(-x, h, st) == -(1 + u);
    s.check("a negative value is rounded away from zero with the same probability, in standard errors", (static_cast<double>(away) / draws - 0.3) / std::sqrt(0.3 * 0.7 / draws), 4);
    bool kept = true;
    for (double v : {1.0, 0.333251953125, -65504.0, std::ldexp(1.0, -24)}) kept = kept && round(v, h, st) == v;
    s.require("a value of the format is left as it is", kept);
    Stream a(9, 4, 0, 0), b(9, 4, 0, 0);
    bool same = true;
    for (int i = 0; i < 1000; i++) same = same && round(x * (1 + i * 1e-4), h, a) == round(x * (1 + i * 1e-4), h, b);
    s.require("the same stream key gives the same roundings", same);
    // Stagnation: 10,000 terms of 1e-4 summed in binary16.
    Stream st2(20261213, 5, 0, 0);
    double nearest = 0, stochastic = 0;
    for (int i = 0; i < 10000; i++) nearest = round(nearest + 1e-4, h), stochastic = round(stochastic + 1e-4, h, st2);
    s.require("a sum of 10,000 terms of 1e-4 in binary16 stagnates below 0.5 when rounded to nearest", nearest < 0.5, std::to_string(nearest));
    s.check("and comes within 3% of 1 when rounded stochastically", stochastic - 1, 0.03);
  }

  // ---- the Rounder ----
  {
    Stream st(1, 6, 0, 0);
    Rounder r(h, Rounding::stochastic, &st), n(bf);
    for (int i = 0; i < 17; i++) r(0.1 * i), n(0.1 * i);
    s.require("a Rounder counts the values it rounds", r.count() == 17 && n.count() == 17);
    bool refused = false;
    try {
      Rounder bad(h, Rounding::stochastic);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    s.require("a stochastic Rounder without a stream is refused", refused);
    Stream g(20261213, 7, 0, 0);
    bool identity = true;
    for (int i = 0; i < 100000; i++) {
      const double x = std::ldexp(g.uniform() - 0.5, static_cast<int>(g.below(2000)) - 1000);
      identity = identity && round(x, f64) == x;
    }
    s.require("binary64 leaves every double as it is", identity);
  }

  return s.done();
}
