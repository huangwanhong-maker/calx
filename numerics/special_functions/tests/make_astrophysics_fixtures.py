"""Reference values of Bessel, elliptic and Faddeeva functions and of exponential integrals, by mpmath at 40 digits: the arrays of
check_bessel.cpp, check_elliptic.cpp, check_faddeeva.cpp and check_exponential_integrals.cpp, printed as C++ (decision 0025).

Run: python make_astrophysics_fixtures.py > fixtures/astrophysics-reference.inc
"""
import mpmath as mp

mp.mp.dps = 40


def row(*v):
    return "{" + ", ".join(x if isinstance(x, str) else mp.nstr(mp.mpf(x), 18, min_fixed=0, max_fixed=0) for x in v) + "}"


def table(name, width, rows):
    print(f"inline constexpr double {name}[][{width}] = {{\n    " + ",\n    ".join(rows) + "};")


print("// Made by make_astrophysics_fixtures.py with mpmath %s at 40 digits. Do not edit." % mp.__version__)
table("bessel_j_reference", 3, [row(str(n), x, mp.besselj(n, x)) for n in (0, 1, 2, 7, 40) for x in (0.1, 1.0, 5.5, 30.25, 250.0)])
table("bessel_i_reference", 3, [row(str(n), x, mp.besseli(n, x) * mp.exp(-x)) for n in (0, 1, 3) for x in (0.1, 1.0, 12.5, 80.0, 900.0)])
table("bessel_k_reference", 3, [row(nu, x, mp.besselk(mp.mpf(nu), x) * mp.exp(x)) for nu in (0, 1, mp.mpf(1) / 3, mp.mpf(5) / 3, 7.25) for x in (mp.mpf("1e-3"), 0.1, 1.0, 12.5, 300.0)])
sph = lambda l, x: mp.sqrt(mp.pi / (2 * x)) * mp.besselj(l + mp.mpf(1) / 2, x)
table("spherical_reference", 3, [row(str(l), x, sph(l, x)) for x in (1e-5, 0.3, 2.0, 11.0, 100.0, 2500.0) for l in (0, 1, 2, 10, 50, 99, 400, 2400) if abs(sph(l, x)) > 1e-250])
rf = lambda x, y, z: mp.elliprf(x, y, z)
table("carlson_reference", 6, [row(x, y, z, p, mp.elliprf(x, y, z), mp.elliprj(x, y, z, p)) for x, y, z, p in ((0, 1, 2, 1.5), (1, 2, 4, 3), (0.5, 1, 0.1, 25), (1e-8, 1, 1e4, 0.01), (2, 3, 5, 5))])
table("carlson_d_reference", 4, [row(x, y, z, mp.elliprd(x, y, z)) for x, y, z in ((0, 2, 1), (2, 3, 4), (1e-6, 1, 100), (5, 0.01, 0.3))])
table("legendre_reference", 6, [row(phi, m, n, mp.ellipf(phi, m), mp.ellipe(phi, m), mp.ellippi(n, phi, m)) for phi in (0.2, 1.1, 1.5) for m, n in ((0.3, 0.5), (0.99, -2.0), (-3.0, 0.9))])
table("complete_reference", 5, [row(m, n, mp.ellipk(m), mp.ellipe(m), mp.ellippi(n, m)) for m, n in ((0, 0.2), (0.5, -1.0), (mp.mpf("0.999999"), 0.5), (-8.0, 0.75))])


def w(z):
    return mp.exp(-z * z) * mp.erfc(-mp.j * z)


pts = [(0, 0), (0.001, 1e-9), (0.5, 0.01), (1.3, 1e-6), (3.0, 1e-12), (2.2, 0.4), (0.3, 2.5), (6.5, 0.2), (6.0, 1e-3), (25.0, 1e-5), (40.0, 30.0), (1000.0, 0.1), (-1.5, 0.7), (0.8, -0.6)]
table("faddeeva_reference", 4, [row(x, y, w(mp.mpc(x, y)).real, w(mp.mpc(x, y)).imag) for x, y in pts])
table("expint_reference", 3, [row(str(n), x, mp.expint(n, x)) for n in (1, 2, 3, 8) for x in (1e-6, 0.2, 0.999, 1.001, 3.0, 20.0, 400.0)])
table("ei_reference", 2, [row(x, mp.ei(x)) for x in (-5.0, -0.1, 1e-4, 0.3, 0.5, 2.0, 12.0, 39.9, 40.1, 300.0)])
table("sici_reference", 3, [row(x, mp.si(x), mp.ci(x)) for x in (1e-5, 0.1, 1.0, 3.9, 4.1, 10.0, 77.0, 5000.0)])
