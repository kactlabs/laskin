import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import org.hipparchus.analysis.differentiation.DSFactory;
import org.hipparchus.analysis.differentiation.DerivativeStructure;
import org.hipparchus.clustering.CentroidCluster;
import org.hipparchus.clustering.Cluster;
import org.hipparchus.clustering.DBSCANClusterer;
import org.hipparchus.util.DoublePoint;
import org.hipparchus.clustering.FuzzyKMeansClusterer;
import org.hipparchus.clustering.KMeansPlusPlusClusterer;
import org.hipparchus.distance.EuclideanDistance;
import org.hipparchus.complex.Complex;
import org.hipparchus.ode.ODEIntegrator;
import org.hipparchus.ode.OrdinaryDifferentialEquation;
import org.hipparchus.ode.nonstiff.AdamsBashforthIntegrator;
import org.hipparchus.ode.nonstiff.AdamsMoultonIntegrator;
import org.hipparchus.ode.nonstiff.GraggBulirschStoerIntegrator;
import org.hipparchus.random.MersenneTwister;
import org.hipparchus.transform.DctNormalization;
import org.hipparchus.transform.DftNormalization;
import org.hipparchus.transform.DstNormalization;
import org.hipparchus.transform.FastCosineTransformer;
import org.hipparchus.transform.FastFourierTransformer;
import org.hipparchus.transform.FastSineTransformer;
import org.hipparchus.transform.TransformType;

/**
 * Writes the v0.4 Hipparchus 5.0 reference data (Requirements 2, 3, 15 and 16): fft.json,
 * taylor.json, ode_multistep.json and cluster.json. Every output number comes from a
 * Hipparchus call. Only the inputs are typed in or built from closed formulas.
 * Usage: TransformReferenceGenerator OUTPUT_DIR
 */
public final class TransformReferenceGenerator {
    private static String num(double v) { return ReferenceGenerator.num(v); }
    private static String arr(double[] v) { return ReferenceGenerator.arr(v); }
    private static String str(String s) { return ReferenceGenerator.str(s); }
    private static String strs(String... s) { return ReferenceGenerator.strs(s); }

    private static double[] real(Complex[] z) {
        double[] out = new double[z.length];
        for (int i = 0; i < z.length; i++) { out[i] = z[i].getReal(); }
        return out;
    }
    private static double[] imag(Complex[] z) {
        double[] out = new double[z.length];
        for (int i = 0; i < z.length; i++) { out[i] = z[i].getImaginary(); }
        return out;
    }
    private static String ints(int[] v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) { sb.append(i == 0 ? "" : ", ").append(v[i]); }
        return sb.append("]").toString();
    }
    private static double[] signal(int n, double phase) {
        double[] x = new double[n];
        for (int i = 0; i < n; i++) {
            x[i] = Math.sin(0.7 * i + phase) + 0.5 * Math.cos(2.3 * i) + 0.01 * i;
        }
        return x;
    }

    // ------------------------------------------------------------------ transforms
    static void fft(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        FastFourierTransformer f = new FastFourierTransformer(DftNormalization.STANDARD);
        for (int n : new int[] {8, 64, 1024}) {
            double[] x = signal(n, 0.0);
            Complex[] spectrum = f.transform(x, TransformType.FORWARD);
            cases.add("{\"kind\": \"dft_real\", \"n\": " + n + ", \"phase\": 0.0, \"re\": " + arr(real(spectrum))
                + ", \"im\": " + arr(imag(spectrum)) + "}");
        }
        // Complex input, forward and inverse.
        double[] re = signal(16, 0.3);
        double[] im = signal(16, 1.1);
        Complex[] z = new Complex[16];
        for (int i = 0; i < 16; i++) { z[i] = new Complex(re[i], im[i]); }
        Complex[] fwd = f.transform(z, TransformType.FORWARD);
        Complex[] inv = f.transform(z, TransformType.INVERSE);
        cases.add("{\"kind\": \"dft_complex\", \"n\": 16, \"phase_re\": 0.3, \"phase_im\": 1.1"
            + ", \"forward_re\": " + arr(real(fwd)) + ", \"forward_im\": " + arr(imag(fwd))
            + ", \"inverse_re\": " + arr(real(inv)) + ", \"inverse_im\": " + arr(imag(inv)) + "}");
        // DCT-I: length 2^k + 1.
        for (int n : new int[] {9, 65}) {
            double[] x = signal(n, 0.2);
            double[] y = new FastCosineTransformer(DctNormalization.STANDARD_DCT_I).transform(x, TransformType.FORWARD);
            cases.add("{\"kind\": \"dct1\", \"n\": " + n + ", \"phase\": 0.2, \"y\": " + arr(y) + "}");
        }
        // DST-I: length 2^k, first sample zero.
        for (int n : new int[] {8, 64}) {
            double[] x = signal(n, 0.4);
            x[0] = 0.0;
            double[] y = new FastSineTransformer(DstNormalization.STANDARD_DST_I).transform(x, TransformType.FORWARD);
            cases.add("{\"kind\": \"dst1\", \"n\": " + n + ", \"phase\": 0.4, \"y\": " + arr(y) + "}");
        }
        // Hadamard, natural order.
        for (int n : new int[] {8, 64}) {
            double[] x = signal(n, 0.6);
            double[] y = new org.hipparchus.transform.FastHadamardTransformer().transform(x, TransformType.FORWARD);
            cases.add("{\"kind\": \"hadamard\", \"n\": " + n + ", \"phase\": 0.6, \"y\": " + arr(y) + "}");
        }
        ReferenceGenerator.write(dir, "fft.json",
            "FastFourierTransformer (STANDARD), FastCosineTransformer (STANDARD_DCT_I), FastSineTransformer (STANDARD_DST_I), FastHadamardTransformer",
            "{\"signal\": \"x[i] = sin(0.7 i + phase) + 0.5 cos(2.3 i) + 0.01 i\", \"lengths\": \"powers of two (DCT-I: 2^k + 1)\"}",
            "{\"rel_to_max\": 1e-12}",
            strs("Hipparchus transforms powers of two only. Laskin accepts any length, so only powers of two are compared.",
                 "Hipparchus STANDARD_DCT_I and STANDARD_DST_I carry a factor 1/2 relative to scipy/Laskin types 1 (Laskin = 2 x Hipparchus).",
                 "Hipparchus DST-I takes N samples with the first equal to zero and returns N values. Laskin dst(type 1) takes the N - 1 samples x[1:]."),
            cases);
    }

    // ------------------------------------------------------------------ Taylor
    static void taylor(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        int order = 4;
        double[][] points = {{0.7, 1.3, -0.4}, {1.9, 0.6, 0.8}};
        for (int fn = 0; fn < 2; fn++) {
            for (double[] p : points) {
                DSFactory fac = new DSFactory(3, order);
                DerivativeStructure x = fac.variable(0, p[0]);
                DerivativeStructure y = fac.variable(1, p[1]);
                DerivativeStructure z = fac.variable(2, p[2]);
                DerivativeStructure f;
                if (fn == 0) {
                    f = x.multiply(y).exp().multiply(z.sin()).add(x.pow(3).divide(y.add(2.0)));
                } else {
                    f = x.multiply(x).add(y.multiply(y)).sqrt().log().add(DerivativeStructure.atan2(y, x)).multiply(z.cos().add(2.0));
                }
                List<String> idx = new ArrayList<>();
                List<Double> vals = new ArrayList<>();
                for (int a = 0; a <= order; a++) {
                    for (int b = 0; a + b <= order; b++) {
                        for (int c = 0; a + b + c <= order; c++) {
                            idx.add("[" + a + ", " + b + ", " + c + "]");
                            vals.add(f.getPartialDerivative(a, b, c));
                        }
                    }
                }
                StringBuilder sb = new StringBuilder("{\"function\": " + fn + ", \"x\": " + arr(p) + ", \"order\": " + order
                    + ", \"derivatives\": [");
                for (int i = 0; i < idx.size(); i++) {
                    sb.append(i == 0 ? "" : ", ").append("{\"alpha\": ").append(idx.get(i)).append(", \"value\": ")
                        .append(num(vals.get(i))).append("}");
                }
                cases.add(sb.append("]}").toString());
            }
        }
        ReferenceGenerator.write(dir, "taylor.json", "DSFactory, DerivativeStructure.getPartialDerivative",
            "{\"function_0\": \"exp(x y) sin(z) + x^3 / (y + 2)\", \"function_1\": \"(log(sqrt(x^2 + y^2)) + atan2(y, x)) (cos(z) + 2)\", \"variables\": 3, \"order\": 4}",
            "{\"rel\": 1e-10, \"abs\": 1e-10}",
            strs("Hipparchus returns partial derivatives. Laskin Taylor.derivative(alpha) returns the same quantity (coefficient times the product of factorials)."),
            cases);
    }

    // ------------------------------------------------------------------ multistep ODEs
    static OrdinaryDifferentialEquation oscillator() { return ReferenceGenerator.oscillator(); }

    static void odeMultistep(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        double[] sho = {1.0, 0.0};
        double a = 7.0e6;
        double e = 0.1;
        double rp = a * (1.0 - e);
        double vp = Math.sqrt(ReferenceGenerator.MU * (1.0 + e) / rp);
        double period = 2.0 * Math.PI * Math.sqrt(a * a * a / ReferenceGenerator.MU);
        double[] kep = {rp, 0.0, 0.0, 0.0, vp, 0.0};
        double tolOsc = 1e-7;
        cases.add(ReferenceGenerator.odeCase("oscillator, GBS rtol 1e-12 atol 1e-12", "gbs", sho, 10.0,
            new GraggBulirschStoerIntegrator(1e-9, 1.0, 1e-12, 1e-12), oscillator(), "{\"abs\": [" + tolOsc + ", " + tolOsc + "]}"));
        cases.add(ReferenceGenerator.odeCase("oscillator, Adams-Bashforth 6 steps rtol 1e-11 atol 1e-11", "adams_bashforth_6", sho, 10.0,
            new AdamsBashforthIntegrator(6, 1e-9, 1.0, 1e-11, 1e-11), oscillator(), "{\"abs\": [" + tolOsc + ", " + tolOsc + "]}"));
        cases.add(ReferenceGenerator.odeCase("oscillator, Adams-Moulton 5 steps (order 6) rtol 1e-11 atol 1e-11", "adams_moulton_6", sho, 10.0,
            new AdamsMoultonIntegrator(5, 1e-9, 1.0, 1e-11, 1e-11), oscillator(), "{\"abs\": [" + tolOsc + ", " + tolOsc + "]}"));
        double[] atol = {1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9};
        double[] rtol = {1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12};
        String kepTol = "{\"abs\": [1e-2, 1e-2, 1e-2, 1e-5, 1e-5, 1e-5]}";
        cases.add(ReferenceGenerator.odeCase("Kepler a=7000 km e=0.1, 5 orbits, GBS", "gbs", kep, 5.0 * period,
            new GraggBulirschStoerIntegrator(1e-3, 100.0, atol, rtol), ReferenceGenerator.kepler(), kepTol));
        ReferenceGenerator.write(dir, "ode_multistep.json",
            "GraggBulirschStoerIntegrator, AdamsBashforthIntegrator, AdamsMoultonIntegrator",
            "{\"mu_m3_s2\": 3.986004418e14, \"kepler\": \"perigee start, a = 7e6 m, e = 0.1\", \"adaptive\": \"Hipparchus constructor (minStep, maxStep, absTol, relTol)\"}",
            "{\"note\": \"see the tolerance of each case\"}",
            strs("Step and order selection differ between Hipparchus and Laskin, so final states agree to the solver accuracy, not to rounding. Case tolerances reflect that.",
                 "Hipparchus AdamsMoulton with n steps has order n + 1. The cases use order 6 for both libraries.",
                 "Hipparchus and Laskin start the Adams methods with different one-step methods."),
            cases);
    }

    // ------------------------------------------------------------------ clustering
    static double[][] blobs() {
        double[][] centers = {{0.0, 0.0}, {10.0, 0.0}, {5.0, 9.0}};
        double[][] pts = new double[60][];
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < 20; i++) {
                double r = Math.sqrt((i + 0.5) / 20.0);
                double th = 2.399963229728653 * i;
                pts[c * 20 + i] = new double[] {centers[c][0] + r * Math.cos(th), centers[c][1] + r * Math.sin(th)};
            }
        }
        return pts;
    }
    static List<DoublePoint> wrap(double[][] pts) {
        List<DoublePoint> out = new ArrayList<>();
        for (double[] p : pts) { out.add(new DoublePoint(p)); }
        return out;
    }
    /** Labels by first appearance over the points, noise (no cluster) is -1. */
    static int[] canonical(List<DoublePoint> pts, List<? extends Cluster<DoublePoint>> clusters) {
        Map<DoublePoint, Integer> owner = new IdentityHashMap<>();
        for (int k = 0; k < clusters.size(); k++) {
            for (DoublePoint p : clusters.get(k).getPoints()) { owner.put(p, k); }
        }
        int[] labels = new int[pts.size()];
        Map<Integer, Integer> remap = new java.util.HashMap<>();
        for (int i = 0; i < labels.length; i++) {
            Integer k = owner.get(pts.get(i));
            if (k == null) { labels[i] = -1; continue; }
            labels[i] = remap.computeIfAbsent(k, key -> remap.size());
        }
        return labels;
    }
    static double[][] centersInLabelOrder(List<DoublePoint> pts, List<CentroidCluster<DoublePoint>> clusters, int[] labels) {
        Map<DoublePoint, Integer> owner = new IdentityHashMap<>();
        for (int k = 0; k < clusters.size(); k++) {
            for (DoublePoint p : clusters.get(k).getPoints()) { owner.put(p, k); }
        }
        double[][] out = new double[clusters.size()][];
        for (int i = 0; i < labels.length; i++) {
            out[labels[i]] = clusters.get(owner.get(pts.get(i))).getCenter().values();
        }
        return out;
    }

    static void cluster(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        double[][] pts = blobs();
        List<DoublePoint> list = wrap(pts);
        KMeansPlusPlusClusterer<DoublePoint> km = new KMeansPlusPlusClusterer<>(3, 100, new EuclideanDistance(), new MersenneTwister(1L));
        List<CentroidCluster<DoublePoint>> kc = km.cluster(list);
        int[] kl = canonical(list, kc);
        cases.add("{\"kind\": \"kmeans\", \"points\": " + ReferenceGenerator.mat(pts) + ", \"k\": 3, \"labels\": " + ints(kl)
            + ", \"centers\": " + ReferenceGenerator.mat(centersInLabelOrder(list, kc, kl)) + "}");
        FuzzyKMeansClusterer<DoublePoint> fz = new FuzzyKMeansClusterer<>(3, 2.0, 1000, new EuclideanDistance(), 1e-12, new MersenneTwister(2L));
        List<CentroidCluster<DoublePoint>> fc = fz.cluster(list);
        int[] fl = canonical(list, fc);
        double[][] memb = fz.getMembershipMatrix().getData();
        // Memberships follow the cluster order of fc. Re-order the columns to the label order.
        double[][] ordered = new double[memb.length][fc.size()];
        Map<Integer, Integer> labelOfCluster = new java.util.HashMap<>();
        Map<DoublePoint, Integer> owner = new IdentityHashMap<>();
        for (int k = 0; k < fc.size(); k++) {
            for (DoublePoint p : fc.get(k).getPoints()) { owner.put(p, k); }
        }
        for (int i = 0; i < fl.length; i++) { labelOfCluster.put(owner.get(list.get(i)), fl[i]); }
        for (int i = 0; i < memb.length; i++) {
            for (int k = 0; k < fc.size(); k++) { ordered[i][labelOfCluster.get(k)] = memb[i][k]; }
        }
        cases.add("{\"kind\": \"fuzzy_kmeans\", \"points\": " + ReferenceGenerator.mat(pts) + ", \"k\": 3, \"fuzziness\": 2.0"
            + ", \"labels\": " + ints(fl) + ", \"centers\": " + ReferenceGenerator.mat(centersInLabelOrder(list, fc, fl))
            + ", \"memberships\": " + ReferenceGenerator.mat(ordered) + "}");
        // DBSCAN: two dense blobs plus three isolated points.
        double[][] dpts = new double[43][];
        System.arraycopy(pts, 0, dpts, 0, 40);
        dpts[40] = new double[] {5.0, 9.0};
        dpts[41] = new double[] {-6.0, 6.0};
        dpts[42] = new double[] {14.0, -5.0};
        List<DoublePoint> dlist = wrap(dpts);
        double eps = 1.5;
        int minPts = 4;
        List<org.hipparchus.clustering.Cluster<DoublePoint>> dc = new DBSCANClusterer<DoublePoint>(eps, minPts, new EuclideanDistance()).cluster(dlist);
        cases.add("{\"kind\": \"dbscan\", \"points\": " + ReferenceGenerator.mat(dpts) + ", \"eps\": " + num(eps)
            + ", \"min_pts\": " + minPts + ", \"labels\": " + ints(canonical(dlist, dc)) + "}");
        ReferenceGenerator.write(dir, "cluster.json",
            "KMeansPlusPlusClusterer, FuzzyKMeansClusterer, DBSCANClusterer",
            "{\"points\": \"three spiral blobs of 20 points, radius at most 1, centres (0,0), (10,0), (5,9)\", \"distance\": \"EuclideanDistance\"}",
            "{\"centers_abs\": 1e-9, \"fuzzy_centers_abs\": 1e-6, \"memberships_abs\": 1e-6}",
            strs("Random seeding differs between the libraries, so only data with well separated clusters is compared, as a partition: labels are renumbered by first appearance.",
                 "Whether minPts counts the point itself may differ between the libraries. The blob points have many more neighbours than minPts, and the isolated points have none, so the convention does not change the result.",
                 "Noise is labelled -1 in both."),
            cases);
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: TransformReferenceGenerator OUTPUT_DIR");
        }
        Path dir = Paths.get(args[0]);
        fft(dir);
        taylor(dir);
        odeMultistep(dir);
        cluster(dir);
        System.out.println("Wrote v0.4 reference data for Hipparchus " + ReferenceGenerator.VERSION + " to " + dir);
    }
}
