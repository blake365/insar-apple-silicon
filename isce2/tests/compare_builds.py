#!/usr/bin/env python3
"""Compare an unmodified ISCE2 build with a patched one on synthetic data.

    python compare_builds.py --base INSTALL_DIR --patched INSTALL_DIR --stack ISCE2_SRC/contrib/stack

INSTALL_DIR is a CMAKE_INSTALL_PREFIX. Each build runs in its own process.

  geo2rdr   terrain placed at known azimuth lines and range bins
  resamp    band-limited noise with a TOPS-style azimuth carrier
            (Fortran from the base build, Metal from the patched one)
  ampcor    two images with a known sub-pixel shift (exercises the vDSP FFT)
"""
import argparse, datetime, os, subprocess, sys, tempfile, time
import numpy as np

WVL, SLR, DT, R0 = 0.05546576, 2.329562, 2.0555563e-3, 800000.0
LINES, WIDTH = 1500, 6000
PAD = 10    # radar grid margin, so no target sits exactly on the image edge


def orbit_state(t):
    """Circular orbit, 98 degree inclination, passing over about 35 N."""
    r, w, inc = 7.07e6, 1.0617e-3, np.deg2rad(98.2)
    a = np.deg2rad(35.4) + w * np.asarray(t)
    p = r * np.stack([np.cos(a), np.sin(a) * np.cos(inc), np.sin(a) * np.sin(inc)], -1)
    v = r * w * np.stack([-np.sin(a), np.cos(a) * np.cos(inc), np.cos(a) * np.sin(inc)], -1)
    return p, v


def terrain(shape):
    y, x = np.mgrid[: shape[0], : shape[1]]
    return 900 + 700 * np.sin(x / 310.0) * np.cos(y / 170.0) + 250 * np.sin(x / 47.0 + y / 61.0)


def write_image(path, arr, kind):
    import isceobj
    arr.tofile(path)
    img = isceobj.createSlcImage() if kind == "CFLOAT" else isceobj.createImage()
    img.initImage(path, "read", arr.shape[1], kind)
    img.setLength(arr.shape[0])
    img.renderHdr()
    img.renderVRT()


def run_geo2rdr(d):
    import isceobj
    from isceobj.Orbit.Orbit import Orbit, StateVector
    from isceobj.Planet.Planet import Planet
    from zerodop.geo2rdr import createGeo2rdr
    start = datetime.datetime(2020, 1, 1, 12, 0, 0)
    planet = Planet(pname="Earth")
    a, e2 = planet.ellipsoid.a, planet.ellipsoid.e2
    hgt = terrain((LINES, WIDTH))
    line, col = np.mgrid[:LINES, :WIDTH]
    s, v = orbit_state((np.arange(LINES) * DT))
    s, v = s[:, None, :], v[:, None, :]
    rng = (R0 + col * SLR)[..., None]
    vh = v / np.linalg.norm(v, axis=-1, keepdims=True)
    down = -s / np.linalg.norm(s, axis=-1, keepdims=True)
    down = down - (down * vh).sum(-1, keepdims=True) * vh
    down /= np.linalg.norm(down, axis=-1, keepdims=True)
    right = np.cross(vh, -down)
    # Bisect the look angle until the point sits at the wanted ellipsoid height.
    def llh(p):
        lon = np.arctan2(p[..., 1], p[..., 0]); q = np.hypot(p[..., 0], p[..., 1])
        lat = np.arctan2(p[..., 2], q * (1 - e2))
        for _ in range(6):
            N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2); h = q / np.cos(lat) - N
            lat = np.arctan2(p[..., 2], q * (1 - e2 * N / (N + h)))
        N = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
        return lat, lon, q / np.cos(lat) - N
    lo = np.full(hgt.shape, np.deg2rad(10.0)); hi = np.full(hgt.shape, np.deg2rad(60.0))
    for _ in range(48):
        mid = 0.5 * (lo + hi); m = mid[..., None]
        h = llh(s + rng * (np.cos(m) * down + np.sin(m) * right))[2]
        low = h < hgt; lo = np.where(low, mid, lo); hi = np.where(low, hi, mid)
    m = (0.5 * (lo + hi))[..., None]
    lat, lon, h = llh(s + rng * (np.cos(m) * down + np.sin(m) * right))
    for n, arr in (("lat", np.degrees(lat)), ("lon", np.degrees(lon)), ("hgt", h)):
        write_image(f"{d}/{n}.rdr", arr.astype("f8"), "DOUBLE")
    imgs = {}
    for n in ("lat", "lon", "hgt"):
        imgs[n] = isceobj.createImage(); imgs[n].load(f"{d}/{n}.rdr.xml"); imgs[n].setAccessMode("READ")
    orb = Orbit(); orb.configure()
    for t in np.arange(-60, 70, 10.0):
        p, vv = orbit_state(t)
        sv = StateVector(); sv.configure()
        sv.setTime(start + datetime.timedelta(seconds=float(t)))
        sv.setPosition(p.tolist()); sv.setVelocity(vv.tolist()); orb.addStateVector(sv)
    g = createGeo2rdr(); g.configure()
    g.slantRangePixelSpacing, g.prf, g.radarWavelength = SLR, 1.0 / DT, WVL
    g.orbit, g.width, g.length = orb, WIDTH + 2 * PAD, LINES + 2 * PAD
    g.demLength, g.demWidth = LINES, WIDTH
    g.wireInputPort(name="planet", object=planet)
    g.numberRangeLooks = g.numberAzimuthLooks = 1
    g.lookSide = -1
    g.setSensingStart(start - datetime.timedelta(seconds=PAD * DT)); g.rangeFirstSample = R0 - PAD * SLR; g.dopplerCentroidCoeffs = [0.0]
    g.outputPrecision = "DOUBLE"
    g.rangeOffsetImageName, g.azimuthOffsetImageName = f"{d}/rg.off", f"{d}/az.off"
    g.demImage, g.latImage, g.lonImage = imgs["hgt"], imgs["lat"], imgs["lon"]
    t0 = time.perf_counter(); g.geo2rdr()
    return time.perf_counter() - t0


def run_resamp(d, flatten):
    import isceobj
    import stdproc
    from isceobj.Util.Poly2D import Poly2D
    if os.environ["WHICH"] == "patched":
        from stdproc.stdproc.metal_resamp import createResamp_slc as create
    else:
        create = stdproc.createResamp_slc
    rs = np.random.default_rng(3)
    def poly(coeffs, normaz=1.0):
        p = Poly2D(); p.initPoly(rangeOrder=len(coeffs[0]) - 1, azimuthOrder=len(coeffs) - 1, coeffs=coeffs)
        p.setNormAzimuth(normaz)
        return p
    F = np.fft.fft2(rs.normal(size=(LINES, WIDTH)) + 1j * rs.normal(size=(LINES, WIDTH)))
    F[np.abs(np.fft.fftfreq(LINES)) > 0.3] = 0; F[:, np.abs(np.fft.fftfreq(WIDTH)) > 0.35] = 0
    slc = np.fft.ifft2(F); slc *= 100 / np.abs(slc).std()
    car = [[0.0], [-2.2], [1.45e-3]]            # radians against azimuth line
    az = np.arange(LINES)
    slc = slc * np.exp(1j * (car[1][0] * az + car[2][0] * az ** 2))[:, None]
    write_image(f"{d}/in.slc", slc.astype("c8"), "CFLOAT")
    y, x = np.mgrid[:LINES, :WIDTH]
    write_image(f"{d}/r_rg.off", (2.37 + 3e-4 * x + 0.2 * np.sin(y / 400.0)).astype("f8"), "DOUBLE")
    write_image(f"{d}/r_az.off", (-1.61 + 2e-4 * y + 0.1 * np.sin(x / 900.0)).astype("f8"), "DOUBLE")
    def load(n, slcimg=False):
        i = isceobj.createSlcImage() if slcimg else isceobj.createImage()
        i.load(n + ".xml"); i.setAccessMode("READ"); return i
    r = create()
    r.slantRangePixelSpacing, r.radarWavelength = SLR, WVL
    r.azimuthCarrierPoly, r.dopplerPoly = poly(car), poly([[0.0]])
    r.azimuthOffsetsPoly, r.rangeOffsetsPoly = poly([[0.0]]), poly([[0.0]])
    r.imageIn = load(f"{d}/in.slc", True)
    out = isceobj.createSlcImage(); out.setWidth(WIDTH); out.filename = f"{d}/out{int(flatten)}.slc"; out.setAccessMode("write")
    r.outputWidth, r.outputLines, r.flatten = WIDTH, LINES, flatten
    r.residualRangeImage, r.residualAzimuthImage = load(f"{d}/r_rg.off"), load(f"{d}/r_az.off")
    t0 = time.perf_counter(); r.resamp_slc(imageOut=out)
    return time.perf_counter() - t0


def run_ampcor(d):
    from estimateRangeMisreg import runAmpcor
    rs = np.random.default_rng(4); n = (1500, 6000)
    F = np.fft.fft2(rs.normal(size=n) + 1j * rs.normal(size=n))
    fy, fx = np.fft.fftfreq(n[0])[:, None], np.fft.fftfreq(n[1])[None]
    F = F * ((np.abs(fy) < 0.35) & (np.abs(fx) < 0.35))
    a = np.fft.ifft2(F); b = np.fft.ifft2(F * np.exp(-2j * np.pi * fx * 0.40))
    k = 100 / np.abs(a).std()
    write_image(f"{d}/m.slc", (a * k).astype("c8"), "CFLOAT"); write_image(f"{d}/s.slc", (b * k).astype("c8"), "CFLOAT")
    t0 = time.perf_counter(); f = runAmpcor(f"{d}/m.slc", f"{d}/s.slc")
    dt = time.perf_counter() - t0
    np.save(f"{d}/ampcor.npy", np.array([[o.x, o.y, o.dx, o.dy, o.snr] for o in f]))
    return dt


def worker(d, tests):
    import isce  # noqa: F401
    os.chdir(d)
    t = {}
    if "geo2rdr" in tests: t["geo2rdr"] = run_geo2rdr(d)
    if "resamp" in tests: t["resamp"] = run_resamp(d, False); t["resamp_flat"] = run_resamp(d, True)
    if "ampcor" in tests: t["ampcor"] = run_ampcor(d)
    np.save(f"{d}/times.npy", t, allow_pickle=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True); ap.add_argument("--patched", required=True)
    ap.add_argument("--stack", required=True, help="contrib/stack in an ISCE2 source tree")
    ap.add_argument("--tests", nargs="+", default=["geo2rdr", "resamp", "ampcor"])
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        t = {}
        for which, prefix in (("base", a.base), ("patched", a.patched)):
            d = os.path.join(tmp, which); os.mkdir(d)
            pk = os.path.join(os.path.abspath(prefix), "packages")
            env = dict(os.environ, WHICH=which, ISCE_HOME=f"{pk}/isce2",
                       PYTHONPATH=os.pathsep.join([pk, f"{pk}/isce2", os.path.join(os.path.abspath(a.stack), "topsStack")]))
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", d, *a.tests], env=env,
                               capture_output=not a.verbose, text=True)
            if r.returncode:
                sys.exit(f"{which} build failed\n{(r.stdout or '')[-1500:]}\n{(r.stderr or '')[-3000:]}")
            t[which] = np.load(f"{d}/times.npy", allow_pickle=True).item()
        B, P = f"{tmp}/base", f"{tmp}/patched"
        def times(k): return f"{t['base'][k]:6.2f} s -> {t['patched'][k]:5.2f} s"
        ok = True
        if "geo2rdr" in a.tests:
            for n, unit in (("rg", "range"), ("az", "azimuth")):
                b, p = (np.fromfile(f"{x}/{n}.off", "f8") for x in (B, P))
                bad = np.abs(b) > 1e4
                same = np.array_equal(bad, np.abs(p) > 1e4)
                dmax = np.abs(b - p)[~bad].max(); ok &= bool(same and dmax < 1e-3)
                print(f"geo2rdr {unit:8s} valid {np.mean(~bad):6.1%}  same mask {same}  max |patched-base| {dmax:.1e} px"
                      f"  max error vs truth: base {np.abs(b[~bad] - PAD).max():.1e}, patched {np.abs(p[~bad] - PAD).max():.1e} px")
            print("        time", times("geo2rdr"))
        if "resamp" in a.tests:
            for k, n in (("resamp", "out0"), ("resamp_flat", "out1")):
                b, p = (np.fromfile(f"{x}/{n}.slc", "c8") for x in (B, P))
                v = (np.abs(b) > 1) & (np.abs(p) > 1)
                ph = np.abs(np.angle(b[v] * np.conj(p[v])))
                w = np.abs(b[v]) > 30
                # Metal fills a border about one pixel wide that Fortran leaves at zero.
                both = (b != 0) & (p != 0)
                mask = np.mean((b == 0) != (p == 0)); ok &= bool(ph[w].max() < 0.05 and mask < 1e-3)
                amp = np.abs(np.abs(b) - np.abs(p))[both].max() / np.abs(b).max()
                print(f"{k:12s} edge pixels differ {mask:.2%}  phase diff mean {ph.mean():.1e} max {ph[w].max():.1e} rad"
                      f"  amplitude diff max {amp:.1e} of peak")
                print("        time", times(k), "(includes file I/O)")
        if "ampcor" in a.tests:
            b, p = (np.load(f"{x}/ampcor.npy") for x in (B, P))
            same = b.shape == p.shape and len(b) > 0
            d = np.abs(b - p).max(0) if same else None
            ok &= bool(same and d[2:4].max() < 0.02)
            print(f"ampcor  {len(b)} vs {len(p)} offsets  median range shift {np.median(b[:, 2]) if len(b) else 0:.3f} / {np.median(p[:, 2]) if len(p) else 0:.3f}"
                  + (f"  max |diff| range {d[2]:.1e} azimuth {d[3]:.1e} px" if same else ""))
            print("        time", times("ampcor"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(main())
