import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.function.DoubleUnaryOperator;
import org.hipparchus.analysis.BivariateFunction;
import org.hipparchus.analysis.TrivariateFunction;
import org.hipparchus.analysis.UnivariateFunction;
import org.hipparchus.analysis.integration.RombergIntegrator;
import org.hipparchus.analysis.integration.SimpsonIntegrator;
import org.hipparchus.analysis.integration.TrapezoidIntegrator;
import org.hipparchus.analysis.integration.gauss.GaussIntegratorFactory;
import org.hipparchus.analysis.interpolation.AkimaSplineInterpolator;
import org.hipparchus.analysis.interpolation.BilinearInterpolator;
import org.hipparchus.analysis.interpolation.DividedDifferenceInterpolator;
import org.hipparchus.analysis.interpolation.HermiteInterpolator;
import org.hipparchus.analysis.interpolation.LinearInterpolator;
import org.hipparchus.analysis.interpolation.TrilinearInterpolator;
import org.hipparchus.analysis.polynomials.PolynomialsUtils;
import org.hipparchus.geometry.euclidean.threed.Rotation;
import org.hipparchus.geometry.euclidean.threed.RotationConvention;
import org.hipparchus.geometry.euclidean.threed.RotationOrder;
import org.hipparchus.geometry.euclidean.threed.Vector3D;
import org.hipparchus.geometry.partitioning.Region;
import org.hipparchus.geometry.partitioning.RegionFactory;
import org.hipparchus.geometry.spherical.twod.Circle;
import org.hipparchus.geometry.spherical.twod.S2Point;
import org.hipparchus.geometry.spherical.twod.Sphere2D;
import org.hipparchus.geometry.spherical.twod.SphericalPolygonsSet;
import org.hipparchus.geometry.spherical.twod.SubCircle;
import org.hipparchus.special.Beta;
import org.hipparchus.special.BesselJ;
import org.hipparchus.special.Erf;
import org.hipparchus.special.Gamma;
import org.hipparchus.special.elliptic.carlson.CarlsonEllipticIntegral;
import org.hipparchus.special.elliptic.jacobi.CopolarN;
import org.hipparchus.special.elliptic.jacobi.JacobiEllipticBuilder;
import org.hipparchus.special.elliptic.legendre.LegendreEllipticIntegral;

/**
 * Writes the v0.3 Hipparchus 5.0 reference data (Requirements 11 to 14): geometry.json,
 * interp.json, quad.json and special.json. Every output number comes from a Hipparchus call.
 * Only the inputs are typed in. Usage: GeometryReferenceGenerator OUTPUT_DIR
 */
public final class GeometryReferenceGenerator {
    private static final double THICKNESS = 1e-10;
    private static final RegionFactory<Sphere2D, S2Point, Circle, SubCircle> FACTORY = new RegionFactory<>();

    private static String num(double v) { return ReferenceGenerator.num(v); }
    private static String arr(double[] v) { return ReferenceGenerator.arr(v); }
    private static String mat(double[][] v) { return ReferenceGenerator.mat(v); }
    private static String str(String s) { return ReferenceGenerator.str(s); }

    // ------------------------------------------------------------------ geometry
    static double[] unit(double lonDeg, double latDeg) {
        double lon = Math.toRadians(lonDeg);
        double lat = Math.toRadians(latDeg);
        return new double[] {Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)};
    }

    static double[][] ring(double[][] lonLat) {
        double[][] out = new double[lonLat.length][];
        for (int i = 0; i < lonLat.length; i++) {
            out[i] = unit(lonLat[i][0], lonLat[i][1]);
        }
        return out;
    }

    static double[][] reversed(double[][] r) {
        double[][] out = new double[r.length][];
        for (int i = 0; i < r.length; i++) {
            out[i] = r[r.length - 1 - i];
        }
        return out;
    }

    static double[][] box(double lon0, double lon1, double lat0, double lat1) {
        return new double[][] {{lon0, lat0}, {lon1, lat0}, {lon1, lat1}, {lon0, lat1}};
    }

    static SphericalPolygonsSet polygon(double[][] unitRing) {
        S2Point[] pts = new S2Point[unitRing.length];
        for (int i = 0; i < pts.length; i++) {
            pts[i] = new S2Point(new Vector3D(unitRing[i]));
        }
        return new SphericalPolygonsSet(THICKNESS, pts);
    }

    /** Probe points: away from every boundary used below. */
    static final double[][] PROBES_LONLAT = {
        {30, 25}, {20, 15}, {45, 35}, {60, 30}, {100, -20}, {-120, 45}, {0, 90}, {0, -90},
        {35, 20}, {15, 30}, {200, 5}, {70, 70}, {-30, -60}, {25, 12}
    };

    static String probes(Region<Sphere2D, S2Point, Circle, SubCircle> region) {
        StringBuilder sb = new StringBuilder("[");
        boolean first = true;
        for (double[] ll : PROBES_LONLAT) {
            double[] p = unit(ll[0], ll[1]);
            Region.Location loc = region.checkPoint(new S2Point(new Vector3D(p)));
            if (loc == Region.Location.BOUNDARY) {
                continue;
            }
            sb.append(first ? "" : ", ");
            first = false;
            sb.append("{\"p\": ").append(arr(p)).append(", \"inside\": ")
              .append(loc == Region.Location.INSIDE).append("}");
        }
        return sb.append("]").toString();
    }

    static String regionJson(Region<Sphere2D, S2Point, Circle, SubCircle> r) {
        return "{\"area\": " + num(r.getSize()) + ", \"boundary_length\": " + num(r.getBoundarySize())
            + ", \"probes\": " + probes(r) + "}";
    }

    static String vertsJson(double[][] ring) {
        return mat(ring);
    }

    static String single(String label, double[][] vertices) {
        SphericalPolygonsSet s = polygon(vertices);
        return "{\"kind\": \"polygon\", \"label\": " + str(label) + ", \"vertices\": " + vertsJson(vertices)
            + ", \"region\": " + regionJson(s) + "}";
    }

    static String combine(String label, double[][] a, double[][] b) {
        SphericalPolygonsSet ra = polygon(a);
        SphericalPolygonsSet rb = polygon(b);
        return "{\"kind\": \"combine\", \"label\": " + str(label) + ", \"a\": " + vertsJson(a)
            + ", \"b\": " + vertsJson(b)
            + ", \"region_a\": " + regionJson(ra)
            + ", \"region_b\": " + regionJson(rb)
            + ", \"union\": " + regionJson(FACTORY.union(ra.copySelf(), rb.copySelf()))
            + ", \"intersection\": " + regionJson(FACTORY.intersection(ra.copySelf(), rb.copySelf()))
            + ", \"difference\": " + regionJson(FACTORY.difference(ra.copySelf(), rb.copySelf()))
            + ", \"complement_a\": " + regionJson(FACTORY.getComplement(ra.copySelf())) + "}";
    }

    static String unionMany(String label, double[][]... rings) {
        Region<Sphere2D, S2Point, Circle, SubCircle> acc = polygon(rings[0]);
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < rings.length; i++) {
            sb.append(i == 0 ? "" : ", ").append(vertsJson(rings[i]));
            if (i > 0) {
                acc = FACTORY.union(acc.copySelf(), polygon(rings[i]));
            }
        }
        sb.append("]");
        return "{\"kind\": \"union_many\", \"label\": " + str(label) + ", \"rings\": " + sb
            + ", \"union\": " + regionJson(acc) + "}";
    }

    static void geometry(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        // Rotations. Vector-operator convention: active rotation, the one Laskin documents.
        double[][] axes = {{0, 0, 1}, {1, 2, 3}, {-2, 0.5, 1}, {0.3, -0.4, 0.5}};
        double[] angles = {0.7, 2.5, 3.0, 1.1};
        double[] v = {0.4, -1.3, 2.1};
        for (int i = 0; i < axes.length; i++) {
            Rotation r = new Rotation(new Vector3D(axes[i]), angles[i], RotationConvention.VECTOR_OPERATOR);
            Vector3D w = r.applyTo(new Vector3D(v));
            Vector3D ax = r.getAxis(RotationConvention.VECTOR_OPERATOR);
            cases.add("{\"kind\": \"rotation_axis_angle\", \"axis\": " + arr(axes[i]) + ", \"angle\": "
                + num(angles[i]) + ", \"quaternion\": " + arr(new double[] {r.getQ0(), r.getQ1(), r.getQ2(), r.getQ3()})
                + ", \"matrix\": " + mat(r.getMatrix()) + ", \"vector\": " + arr(v)
                + ", \"rotated\": " + arr(new double[] {w.getX(), w.getY(), w.getZ()})
                + ", \"out_axis\": " + arr(new double[] {ax.getX(), ax.getY(), ax.getZ()})
                + ", \"out_angle\": " + num(r.getAngle()) + "}");
        }
        double[][] euler = {{0.5, 0.2, -0.1}, {-2.0, 1.2, 2.5}, {3.0, -0.7, 0.4}};
        for (double[] e : euler) {
            Rotation r = new Rotation(RotationOrder.ZYX, RotationConvention.VECTOR_OPERATOR, e[0], e[1], e[2]);
            Vector3D w = r.applyTo(new Vector3D(v));
            cases.add("{\"kind\": \"rotation_euler_zyx\", \"angles\": " + arr(e) + ", \"quaternion\": "
                + arr(new double[] {r.getQ0(), r.getQ1(), r.getQ2(), r.getQ3()})
                + ", \"matrix\": " + mat(r.getMatrix()) + ", \"vector\": " + arr(v)
                + ", \"rotated\": " + arr(new double[] {w.getX(), w.getY(), w.getZ()})
                + ", \"out_angles\": " + arr(r.getAngles(RotationOrder.ZYX, RotationConvention.VECTOR_OPERATOR)) + "}");
        }
        // Spherical regions (counter-clockwise seen from outside, interior on the left).
        double[][] octant = {unit(0, 0), unit(90, 0), unit(0, 90)};
        double[][] boxA = ring(box(10, 50, 10, 40));
        double[][] boxB = ring(box(30, 70, 20, 50));
        double[][] boxC = ring(box(20, 60, 0, 30));
        double[][] polar = ring(new double[][] {{0, 60}, {60, 60}, {120, 60}, {180, 60}, {240, 60}, {300, 60}});
        double[][] cross = ring(new double[][] {{170, 20}, {-170, 20}, {-170, 50}, {170, 50}});
        cases.add(single("octant", octant));
        cases.add(single("box", boxA));
        cases.add(single("contains north pole", polar));
        cases.add(single("larger than a hemisphere (reversed polar ring)", reversed(polar)));
        cases.add(single("crosses the 180 degree meridian", cross));
        cases.add(combine("two overlapping boxes", boxA, boxB));
        cases.add(combine("box with a polar cap", boxA, polar));
        cases.add(combine("big box minus a small box inside", ring(box(0, 80, -10, 60)), ring(box(20, 40, 10, 30))));
        cases.add(combine("two disjoint regions", ring(box(10, 40, 10, 30)), ring(box(100, 130, -30, -10))));
        cases.add(unionMany("three overlapping footprints", boxA, boxB, boxC));
        write(dir, "geometry.json", "Rotation, SphericalPolygonsSet, RegionFactory",
            "{\"convention\": \"RotationConvention.VECTOR_OPERATOR\", \"euler_order\": \"RotationOrder.ZYX\", \"hyperplane_thickness\": 1e-10, \"vertex_order\": \"counter-clockwise seen from outside\"}",
            "{\"rotation\": 1e-12, \"area_abs\": 1e-9, \"length_abs\": 1e-9}",
            "[\"Quaternions are compared up to sign, because Laskin stores w >= 0.\", \"Euler angles of a rotation are compared as rotations (matrix), not as angle triples, away from gimbal lock.\", \"Hipparchus regions are built from polygon vertices joined by great-circle arcs. Laskin builds the same polygons.\"]",
            cases);
    }

    // ------------------------------------------------------------------ interpolation
    static double[] at(UnivariateFunction f, double[] xs) {
        double[] out = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            out[i] = f.value(xs[i]);
        }
        return out;
    }

    static double[] vec(double[] x, DoubleUnaryOperator f) {
        double[] out = new double[x.length];
        for (int i = 0; i < x.length; i++) {
            out[i] = f.applyAsDouble(x[i]);
        }
        return out;
    }

    static void interpolation(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        double[] x = {0.0, 0.8, 1.7, 2.5, 3.9, 5.0, 6.2, 7.5};
        double[] y = vec(x, t -> Math.sin(t) + 0.1 * t);
        double[] q = {0.0, 0.3, 0.8, 1.25, 2.0, 2.9, 3.9, 4.4, 5.6, 7.0, 7.5};
        cases.add("{\"kind\": \"linear\", \"x\": " + arr(x) + ", \"y\": " + arr(y) + ", \"query\": " + arr(q)
            + ", \"expected\": " + arr(at(new LinearInterpolator().interpolate(x, y), q)) + "}");
        cases.add("{\"kind\": \"akima\", \"x\": " + arr(x) + ", \"y\": " + arr(y) + ", \"query\": " + arr(q)
            + ", \"expected\": " + arr(at(new AkimaSplineInterpolator().interpolate(x, y), q)) + "}");
        double[] xl = {0.0, 0.5, 1.5, 2.0, 3.5, 4.0};
        double[] yl = vec(xl, t -> Math.exp(-t) * Math.cos(2 * t));
        double[] ql = {0.0, 0.25, 1.0, 1.75, 2.75, 3.75, 4.0};
        cases.add("{\"kind\": \"lagrange\", \"x\": " + arr(xl) + ", \"y\": " + arr(yl) + ", \"query\": " + arr(ql)
            + ", \"expected\": " + arr(at(new DividedDifferenceInterpolator().interpolate(xl, yl), ql)) + "}");
        // Hermite: two nodes, so the global polynomial of Hipparchus equals the piecewise one of Laskin.
        double[][] hv = {{1.0, -0.5, 2.0}, {0.25, 1.5, -3.0}};
        double[] hx = {0.0, 2.0};
        HermiteInterpolator h = new HermiteInterpolator();
        h.addSamplePoint(hx[0], new double[] {hv[0][0]}, new double[] {hv[0][1]}, new double[] {hv[0][2]});
        h.addSamplePoint(hx[1], new double[] {hv[1][0]}, new double[] {hv[1][1]}, new double[] {hv[1][2]});
        double[] qh = {0.0, 0.3, 1.0, 1.6, 2.0};
        double[] eh = new double[qh.length];
        double[] dh = new double[qh.length];
        for (int i = 0; i < qh.length; i++) {
            eh[i] = h.value(qh[i])[0];
            dh[i] = h.derivatives(qh[i], 1)[1][0];
        }
        cases.add("{\"kind\": \"hermite\", \"x\": " + arr(hx) + ", \"values\": " + mat(hv) + ", \"query\": " + arr(qh)
            + ", \"expected\": " + arr(eh) + ", \"expected_derivative\": " + arr(dh) + "}");
        // Grids.
        double[] gx = {0.0, 1.0, 2.5, 4.0};
        double[] gy = {-1.0, 0.0, 1.5, 3.0, 4.0};
        double[] gz = {0.0, 2.0, 3.0};
        double[][] f2 = new double[gx.length][gy.length];
        for (int i = 0; i < gx.length; i++) {
            for (int j = 0; j < gy.length; j++) {
                f2[i][j] = Math.sin(gx[i]) * Math.cos(gy[j]) + gx[i] * gy[j];
            }
        }
        double[][] q2 = {{0.0, -1.0}, {0.5, 0.5}, {1.7, 2.2}, {3.3, 3.9}, {4.0, 4.0}, {2.5, 1.5}};
        BivariateFunction bf = new BilinearInterpolator().interpolate(gx, gy, f2);
        double[] e2 = new double[q2.length];
        for (int i = 0; i < q2.length; i++) {
            e2[i] = bf.value(q2[i][0], q2[i][1]);
        }
        cases.add("{\"kind\": \"bilinear\", \"x\": " + arr(gx) + ", \"y\": " + arr(gy) + ", \"values\": " + mat(f2)
            + ", \"query\": " + mat(q2) + ", \"expected\": " + arr(e2) + "}");
        double[][][] f3 = new double[gx.length][gy.length][gz.length];
        StringBuilder vals = new StringBuilder("[");
        for (int i = 0; i < gx.length; i++) {
            vals.append(i == 0 ? "" : ", ").append("[");
            for (int j = 0; j < gy.length; j++) {
                for (int k = 0; k < gz.length; k++) {
                    f3[i][j][k] = Math.sin(gx[i]) * Math.cos(gy[j]) + gx[i] * gy[j] * gz[k];
                }
                vals.append(j == 0 ? "" : ", ").append(arr(f3[i][j]));
            }
            vals.append("]");
        }
        vals.append("]");
        double[][] q3 = {{0.0, -1.0, 0.0}, {0.5, 0.5, 1.0}, {1.7, 2.2, 2.5}, {3.3, 3.9, 0.3}, {4.0, 4.0, 3.0}};
        TrivariateFunction tf = new TrilinearInterpolator().interpolate(gx, gy, gz, f3);
        double[] e3 = new double[q3.length];
        for (int i = 0; i < q3.length; i++) {
            e3[i] = tf.value(q3[i][0], q3[i][1], q3[i][2]);
        }
        cases.add("{\"kind\": \"trilinear\", \"x\": " + arr(gx) + ", \"y\": " + arr(gy) + ", \"z\": " + arr(gz)
            + ", \"values\": " + vals + ", \"query\": " + mat(q3) + ", \"expected\": " + arr(e3) + "}");
        write(dir, "interp.json",
            "LinearInterpolator, AkimaSplineInterpolator, DividedDifferenceInterpolator, HermiteInterpolator, BilinearInterpolator, TrilinearInterpolator",
            "{\"akima\": \"AkimaSplineInterpolator default (not weighted)\", \"hermite\": \"two nodes, three derivatives orders 0 to 2\"}",
            "{\"rel\": 1e-12, \"abs\": 1e-13}",
            "[\"Cubic spline is not compared: SplineInterpolator is a natural spline and Laskin uses not-a-knot end conditions.\", \"Akima end slopes differ: SciPy Akima1DInterpolator extrapolates two extra slopes, Hipparchus uses three-point differences on the first and last two intervals. Akima is compared on the interior intervals only.\", \"Bicubic is not compared: Hipparchus estimates the derivatives by finite differences and Laskin uses a spline.\", \"Hipparchus HermiteInterpolator is one global polynomial and Laskin is piecewise, so only two-node data is compared.\"]",
            cases);
    }

    // ------------------------------------------------------------------ quadrature
    static final String[] NAMES = {"exp(x)", "x*sin(x)", "1/(1+x^2)", "cos(3x)+x^2"};

    static UnivariateFunction integrand(int i) {
        switch (i) {
            case 0: return Math::exp;
            case 1: return t -> t * Math.sin(t);
            case 2: return t -> 1.0 / (1.0 + t * t);
            default: return t -> Math.cos(3 * t) + t * t;
        }
    }

    static void quadrature(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        double[][] limits = {{0.0, 1.0}, {0.0, Math.PI}, {-1.0, 2.0}, {0.5, 3.5}};
        GaussIntegratorFactory fac = new GaussIntegratorFactory();
        int[] orders = {2, 5, 10, 20, 64};
        for (int i = 0; i < NAMES.length; i++) {
            UnivariateFunction f = integrand(i);
            double a = limits[i][0];
            double b = limits[i][1];
            for (int n : orders) {
                cases.add("{\"kind\": \"gauss_legendre\", \"function\": " + i + ", \"expression\": " + str(NAMES[i])
                    + ", \"a\": " + num(a) + ", \"b\": " + num(b) + ", \"n\": " + n + ", \"value\": "
                    + num(fac.legendre(n, a, b).integrate(f)) + "}");
            }
            double trap = new TrapezoidIntegrator(1e-11, 1e-11, 3, 24).integrate(10_000_000, f, a, b);
            double simp = new SimpsonIntegrator(1e-13, 1e-13, 3, 24).integrate(10_000_000, f, a, b);
            double romb = new RombergIntegrator(1e-14, 1e-14, 3, 30).integrate(10_000_000, f, a, b);
            cases.add("{\"kind\": \"converged\", \"function\": " + i + ", \"expression\": " + str(NAMES[i])
                + ", \"a\": " + num(a) + ", \"b\": " + num(b) + ", \"trapezoid\": " + num(trap)
                + ", \"simpson\": " + num(simp) + ", \"romberg\": " + num(romb) + "}");
        }
        write(dir, "quad.json", "GaussIntegratorFactory.legendre, TrapezoidIntegrator, SimpsonIntegrator, RombergIntegrator",
            "{\"trapezoid_accuracy\": 1e-11, \"simpson_accuracy\": 1e-13, \"romberg_accuracy\": 1e-14}",
            "{\"gauss_rel\": 1e-13, \"converged_abs\": 1e-8}",
            "[\"Gauss-Legendre with the same n uses the same nodes, so the values agree to rounding.\", \"Trapezoid, Simpson and Romberg are compared as converged integrals. The panel counts differ between the libraries, so only the value is compared.\", \"Adaptive Gauss-Kronrod and Lebedev rules have no Hipparchus counterpart. Adaptive Gauss-Kronrod is compared against the converged Hipparchus values.\"]",
            cases);
    }

    // ------------------------------------------------------------------ special functions
    static String pairs(String name, double[] xs, DoubleUnaryOperator f) {
        return "{\"kind\": " + str(name) + ", \"x\": " + arr(xs) + ", \"expected\": " + arr(vec(xs, f)) + "}";
    }

    static void special(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        cases.add(pairs("gamma", new double[] {0.1, 0.5, 1.0, 2.5, 5.0, 10.3, 30.0, -0.5, -2.5}, Gamma::gamma));
        cases.add(pairs("gammaln", new double[] {0.1, 0.5, 1.0, 2.5, 5.0, 10.3, 30.0, 150.0, 1000.0}, Gamma::logGamma));
        double[] ex = {-3.0, -1.0, -0.3, 0.0, 0.2, 0.9, 2.0, 4.0};
        cases.add(pairs("erf", ex, Erf::erf));
        cases.add(pairs("erfc", ex, Erf::erfc));
        cases.add(pairs("erfinv", new double[] {-0.99, -0.5, 0.0, 0.1, 0.5, 0.9, 0.999}, Erf::erfInv));
        double[][] bp = {{0.5, 0.5}, {1.0, 2.0}, {3.5, 2.25}, {10.0, 0.3}, {25.0, 40.0}};
        double[] bl = new double[bp.length];
        for (int i = 0; i < bp.length; i++) {
            bl[i] = Beta.logBeta(bp[i][0], bp[i][1]);
        }
        cases.add("{\"kind\": \"betaln\", \"ab\": " + mat(bp) + ", \"expected\": " + arr(bl) + "}");
        double[][] bj = {{0, 0.5}, {0, 5.0}, {1, 2.0}, {1, 12.5}, {2.5, 3.0}, {5, 10.0}, {10, 7.0}, {0.3, 1.0}};
        double[] bjv = new double[bj.length];
        for (int i = 0; i < bj.length; i++) {
            bjv[i] = BesselJ.value(bj[i][0], bj[i][1]);
        }
        cases.add("{\"kind\": \"bessel_j\", \"vx\": " + mat(bj) + ", \"expected\": " + arr(bjv) + "}");
        double[] lx = {-0.9, -0.2, 0.0, 0.4, 0.95};
        for (int n : new int[] {1, 2, 5, 12}) {
            final int degree = n;
            cases.add("{\"kind\": \"legendre_p\", \"n\": " + n + ", \"x\": " + arr(lx) + ", \"expected\": "
                + arr(vec(lx, t -> PolynomialsUtils.createLegendrePolynomial(degree).value(t))) + "}");
        }
        // Elliptic integrals and functions, parameter m = k^2.
        double[] ms = {-2.0, -0.3, 0.0, 0.1, 0.5, 0.9, 0.999};
        cases.add(pairs("ellipk", ms, LegendreEllipticIntegral::bigK));
        cases.add(pairs("ellipe", ms, LegendreEllipticIntegral::bigE));
        double[][] pm = {{0.3, 0.2}, {1.0, 0.5}, {0.7, -1.0}, {1.2, 0.8}};
        double[] kinc = new double[pm.length];
        double[] einc = new double[pm.length];
        for (int i = 0; i < pm.length; i++) {
            kinc[i] = LegendreEllipticIntegral.bigF(pm[i][0], pm[i][1]);
            einc[i] = LegendreEllipticIntegral.bigE(pm[i][0], pm[i][1]);
        }
        cases.add("{\"kind\": \"ellipkinc\", \"phi_m\": " + mat(pm) + ", \"expected\": " + arr(kinc) + "}");
        cases.add("{\"kind\": \"ellipeinc\", \"phi_m\": " + mat(pm) + ", \"expected\": " + arr(einc) + "}");
        double[][] um = {{0.3, 0.2}, {1.0, 0.5}, {0.7, 0.9}, {2.0, 0.3}, {0.5, 0.0}};
        double[][] jac = new double[um.length][3];
        for (int i = 0; i < um.length; i++) {
            CopolarN n = JacobiEllipticBuilder.build(um[i][1]).valuesN(um[i][0]);
            jac[i] = new double[] {n.sn(), n.cn(), n.dn()};
        }
        cases.add("{\"kind\": \"ellipj\", \"u_m\": " + mat(um) + ", \"expected_sn_cn_dn\": " + mat(jac) + "}");
        // Carlson forms.
        double[][] rc = {{0.0, 0.25}, {1.0, 2.0}, {2.0, 1.0}, {0.5, 4.0}};
        double[][] r3 = {{1.0, 2.0, 3.0}, {0.0, 1.0, 2.0}, {0.5, 0.7, 5.0}, {2.0, 2.0, 2.0}};
        double[][] r4 = {{1.0, 2.0, 3.0, 4.0}, {0.0, 1.0, 2.0, 3.0}, {0.5, 0.7, 5.0, 1.5}};
        double[] vrc = new double[rc.length];
        for (int i = 0; i < rc.length; i++) {
            vrc[i] = CarlsonEllipticIntegral.rC(rc[i][0], rc[i][1]);
        }
        double[] vrd = new double[r3.length];
        double[] vrf = new double[r3.length];
        double[] vrg = new double[r3.length];
        for (int i = 0; i < r3.length; i++) {
            vrd[i] = CarlsonEllipticIntegral.rD(r3[i][0], r3[i][1], r3[i][2]);
            vrf[i] = CarlsonEllipticIntegral.rF(r3[i][0], r3[i][1], r3[i][2]);
            vrg[i] = CarlsonEllipticIntegral.rG(r3[i][0], r3[i][1], r3[i][2]);
        }
        double[] vrj = new double[r4.length];
        for (int i = 0; i < r4.length; i++) {
            vrj[i] = CarlsonEllipticIntegral.rJ(r4[i][0], r4[i][1], r4[i][2], r4[i][3]);
        }
        cases.add("{\"kind\": \"carlson_rc\", \"args\": " + mat(rc) + ", \"expected\": " + arr(vrc) + "}");
        cases.add("{\"kind\": \"carlson_rd\", \"args\": " + mat(r3) + ", \"expected\": " + arr(vrd) + "}");
        cases.add("{\"kind\": \"carlson_rf\", \"args\": " + mat(r3) + ", \"expected\": " + arr(vrf) + "}");
        cases.add("{\"kind\": \"carlson_rg\", \"args\": " + mat(r3) + ", \"expected\": " + arr(vrg) + "}");
        cases.add("{\"kind\": \"carlson_rj\", \"args\": " + mat(r4) + ", \"expected\": " + arr(vrj) + "}");
        write(dir, "special.json",
            "Gamma, Erf, Beta, BesselJ, PolynomialsUtils.createLegendrePolynomial, LegendreEllipticIntegral, JacobiEllipticBuilder, CarlsonEllipticIntegral",
            "{\"elliptic_argument\": \"parameter m = k^2\"}",
            "{\"rel\": 1e-10, \"abs\": 1e-12}",
            "[\"Normalized associated Legendre functions have no Hipparchus counterpart and are not compared.\", \"LegendreEllipticIntegral.bigK(m) for m < 0 differs from Laskin and from mpmath (bigK(-2) = pi/4, mpmath 1.17142). Laskin agrees with mpmath, so ellipk is compared for 0 <= m < 1 only.\", \"Elliptic functions are compared with the parameter m, never the modulus k.\"]",
            cases);
    }

    static void write(Path dir, String name, String algorithm, String settings, String tolerance,
                      String differences, List<String> cases) throws IOException {
        ReferenceGenerator.write(dir, name, algorithm, settings, tolerance, differences, cases);
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: GeometryReferenceGenerator OUTPUT_DIR");
        }
        Path dir = Paths.get(args[0]);
        geometry(dir);
        interpolation(dir);
        quadrature(dir);
        special(dir);
        System.out.println("Wrote v0.3 reference data for Hipparchus " + ReferenceGenerator.VERSION + " to " + dir);
    }
}
