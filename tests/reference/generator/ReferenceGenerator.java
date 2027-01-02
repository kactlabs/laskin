import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.function.DoubleUnaryOperator;

import org.hipparchus.analysis.UnivariateFunction;
import org.hipparchus.analysis.differentiation.DSFactory;
import org.hipparchus.analysis.differentiation.DerivativeStructure;
import org.hipparchus.analysis.differentiation.UnivariateDifferentiableFunction;
import org.hipparchus.analysis.solvers.BisectionSolver;
import org.hipparchus.analysis.solvers.BracketedUnivariateSolver;
import org.hipparchus.analysis.solvers.BracketingNthOrderBrentSolver;
import org.hipparchus.analysis.solvers.BrentSolver;
import org.hipparchus.analysis.solvers.NewtonRaphsonSolver;
import org.hipparchus.analysis.solvers.SecantSolver;
import org.hipparchus.linear.Array2DRowRealMatrix;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.CholeskyDecomposition;
import org.hipparchus.linear.EigenDecompositionSymmetric;
import org.hipparchus.linear.LUDecomposition;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.SingularValueDecomposition;
import org.hipparchus.ode.ODEIntegrator;
import org.hipparchus.ode.ODEState;
import org.hipparchus.ode.ODEStateAndDerivative;
import org.hipparchus.ode.OrdinaryDifferentialEquation;
import org.hipparchus.ode.events.Action;
import org.hipparchus.ode.events.AdaptableInterval;
import org.hipparchus.ode.events.ODEEventDetector;
import org.hipparchus.ode.events.ODEEventHandler;
import org.hipparchus.ode.nonstiff.ClassicalRungeKuttaIntegrator;
import org.hipparchus.ode.nonstiff.DormandPrince54Integrator;
import org.hipparchus.ode.nonstiff.DormandPrince853Integrator;

/**
 * Writes the Hipparchus 5.0 reference data used by tests/reference/.
 *
 * Every number in the output comes from a Hipparchus call made here. Nothing is typed in
 * by hand except the inputs. Usage: ReferenceGenerator OUTPUT_DIR
 */
public final class ReferenceGenerator {

    static final String VERSION = "5.0";

    // ------------------------------------------------------------------ JSON helpers

    static String num(double v) {
        if (Double.isNaN(v) || Double.isInfinite(v)) {
            throw new IllegalStateException("non-finite value in reference data");
        }
        return Double.toString(v);
    }

    static String arr(double[] v) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < v.length; i++) {
            sb.append(i == 0 ? "" : ", ").append(num(v[i]));
        }
        return sb.append("]").toString();
    }

    static String mat(double[][] m) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < m.length; i++) {
            sb.append(i == 0 ? "" : ", ").append(arr(m[i]));
        }
        return sb.append("]").toString();
    }

    static String str(String s) {
        return "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    static String strs(String... s) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < s.length; i++) {
            sb.append(i == 0 ? "" : ", ").append(str(s[i]));
        }
        return sb.append("]").toString();
    }

    /** Assembles a reference file. Caller supplies ready-made JSON fragments. */
    static void write(Path dir, String name, String algorithm, String settings, String tolerance,
                      String differences, List<String> cases) throws IOException {
        StringBuilder sb = new StringBuilder("{\n");
        sb.append("  \"hipparchus_version\": ").append(str(VERSION)).append(",\n");
        sb.append("  \"algorithm\": ").append(str(algorithm)).append(",\n");
        sb.append("  \"settings\": ").append(settings).append(",\n");
        sb.append("  \"tolerance\": ").append(tolerance).append(",\n");
        sb.append("  \"differences\": ").append(differences).append(",\n");
        sb.append("  \"cases\": [\n");
        for (int i = 0; i < cases.size(); i++) {
            sb.append("    ").append(cases.get(i)).append(i + 1 < cases.size() ? ",\n" : "\n");
        }
        sb.append("  ]\n}\n");
        Files.createDirectories(dir);
        Files.write(dir.resolve(name), sb.toString().getBytes(StandardCharsets.UTF_8));
    }

    // ------------------------------------------------------------------ linear algebra

    static void linalg(Path dir) throws IOException {
        double[][] a = {{4.0, 1.0, 0.5}, {1.0, 3.0, -0.25}, {0.5, -0.25, 2.0}};  // symmetric positive definite
        double[][] g = {{2.0, -1.0, 0.5}, {1.0, 3.0, 2.0}, {-0.5, 4.0, 1.0}};    // general, non symmetric
        double[] b = {1.0, -2.0, 3.0};
        List<String> cases = new ArrayList<>();
        for (double[][] m : new double[][][] {a, g}) {
            RealMatrix rm = new Array2DRowRealMatrix(m);
            LUDecomposition lu = new LUDecomposition(rm);
            StringBuilder c = new StringBuilder("{");
            c.append("\"a\": ").append(mat(m));
            c.append(", \"b\": ").append(arr(b));
            c.append(", \"solve\": ").append(arr(lu.getSolver().solve(new ArrayRealVector(b)).toArray()));
            c.append(", \"det\": ").append(num(lu.getDeterminant()));
            c.append(", \"inverse\": ").append(mat(lu.getSolver().getInverse().getData()));
            double[] sv = new SingularValueDecomposition(rm).getSingularValues();
            c.append(", \"singular_values\": ").append(arr(sv));
            c.append(", \"cond\": ").append(num(new SingularValueDecomposition(rm).getConditionNumber()));
            c.append("}");
            cases.add(c.toString());
        }
        // Extra fields for the symmetric positive definite matrix.
        RealMatrix spd = new Array2DRowRealMatrix(a);
        double[][] l = new CholeskyDecomposition(spd).getL().getData();
        double[] ev = new EigenDecompositionSymmetric(spd).getEigenvalues();
        cases.add("{\"a\": " + mat(a) + ", \"cholesky_l\": " + mat(l) + ", \"eigenvalues\": " + arr(ev) + "}");
        write(dir, "linalg.json",
              "LUDecomposition, SingularValueDecomposition, CholeskyDecomposition, EigenDecompositionSymmetric",
              "{\"notes\": \"Hipparchus default thresholds. Case 0 and 1 hold solve, det, inverse, singular values and cond. Case 2 holds Cholesky L and eigenvalues.\"}",
              "{\"abs\": 1e-10}",
              strs("Eigenvalue order is not specified, so tests compare sorted values.",
                   "Singular values are compared sorted in descending order."),
              cases);
    }

    // ------------------------------------------------------------------ derivatives

    static void diff(Path dir) throws IOException {
        DSFactory f = new DSFactory(2, 2);
        double[][] points = {{0.7, 1.3}, {-1.2, 0.4}, {2.0, 0.5}};
        String[] names = {
            "x*sin(y) + exp(x*y)",
            "log(1 + x*x) / (1 + y*y) + atan2(y, x)",
            "sqrt(x*x + y*y) * cosh(x - y)"
        };
        List<String> cases = new ArrayList<>();
        for (int k = 0; k < names.length; k++) {
            for (double[] p : points) {
                DerivativeStructure x = f.variable(0, p[0]);
                DerivativeStructure y = f.variable(1, p[1]);
                DerivativeStructure r;
                if (k == 0) {
                    r = x.multiply(y.sin()).add(x.multiply(y).exp());
                } else if (k == 1) {
                    r = x.multiply(x).add(1.0).log().divide(y.multiply(y).add(1.0))
                            .add(org.hipparchus.analysis.differentiation.DerivativeStructure.atan2(y, x));
                } else {
                    r = x.multiply(x).add(y.multiply(y)).sqrt().multiply(x.subtract(y).cosh());
                }
                double[] grad = {r.getPartialDerivative(1, 0), r.getPartialDerivative(0, 1)};
                double[][] hess = {
                    {r.getPartialDerivative(2, 0), r.getPartialDerivative(1, 1)},
                    {r.getPartialDerivative(1, 1), r.getPartialDerivative(0, 2)}};
                cases.add("{\"function\": " + k + ", \"expression\": " + str(names[k]) + ", \"x\": " + arr(p)
                    + ", \"value\": " + num(r.getValue()) + ", \"gradient\": " + arr(grad)
                    + ", \"hessian\": " + mat(hess) + "}");
            }
        }
        write(dir, "diff.json", "DerivativeStructure (DSFactory(2, 2))",
              "{\"free_parameters\": 2, \"order\": 2}",
              "{\"rel\": 1e-12, \"abs\": 1e-12}",
              strs("Hipparchus uses Taylor-series derivative structures. Laskin uses forward-mode Gradient and Hessian. Both are exact to rounding, so results agree to rounding error."),
              cases);
    }

    // ------------------------------------------------------------------ root finding

    interface Fn { double at(double x); double d(double x); }

    static void roots(Path dir) throws IOException {
        Fn cubic = new Fn() {
            public double at(double x) { return x * x * x - 2.0 * x - 5.0; }
            public double d(double x) { return 3.0 * x * x - 2.0; }
        };
        Fn cosfix = new Fn() {
            public double at(double x) { return Math.cos(x) - x; }
            public double d(double x) { return -Math.sin(x) - 1.0; }
        };
        String[] fnames = {"x^3 - 2x - 5", "cos(x) - x"};
        Fn[] fns = {cubic, cosfix};
        double[][] brackets = {{2.0, 3.0}, {0.0, 1.0}};
        double acc = 1e-12;
        int maxEval = 200;
        List<String> cases = new ArrayList<>();
        for (int k = 0; k < 2; k++) {
            final int kk = k;
            Fn fn = fns[k];
            UnivariateFunction uf = fn::at;
            UnivariateDifferentiableFunction udf = new UnivariateDifferentiableFunction() {
                public double value(double x) { return fn.at(x); }
                public <T extends org.hipparchus.analysis.differentiation.Derivative<T>> T value(T x) {
                    return kk == 0
                        ? x.multiply(x).multiply(x).subtract(x.multiply(2.0)).subtract(5.0)
                        : x.cos().subtract(x);
                }
            };
            double lo = brackets[k][0];
            double hi = brackets[k][1];
            double[] r = {
                new BrentSolver(acc).solve(maxEval, uf, lo, hi),
                new BisectionSolver(acc).solve(maxEval, uf, lo, hi),
                new SecantSolver(acc).solve(maxEval, uf, lo, hi),
                new NewtonRaphsonSolver(acc).solve(maxEval, udf, lo, hi)
            };
            String[] m = {"brent", "bisection", "secant", "newton"};
            for (int i = 0; i < 4; i++) {
                cases.add("{\"function\": " + k + ", \"expression\": " + str(fnames[k]) + ", \"method\": "
                    + str(m[i]) + ", \"bracket\": " + arr(brackets[k]) + ", \"root\": " + num(r[i])
                    + ", \"residual\": " + num(fn.at(r[i])) + "}");
            }
        }
        write(dir, "roots.json",
              "BrentSolver, BisectionSolver, SecantSolver, NewtonRaphsonSolver",
              "{\"absolute_accuracy\": 1e-12, \"max_evaluations\": 200, \"newton_start\": \"midpoint of bracket\", \"secant_starts\": \"bracket ends\"}",
              "{\"abs\": 1e-10}",
              strs("Only the root is compared. Iteration counts and evaluation counts differ between the libraries.",
                   "Both roots are simple, so any converged solver lands within the tolerance of the true root."),
              cases);
    }

    // ------------------------------------------------------------------ ODEs

    static OrdinaryDifferentialEquation oscillator() {
        return new OrdinaryDifferentialEquation() {
            public int getDimension() { return 2; }
            public double[] computeDerivatives(double t, double[] y) { return new double[] {y[1], -y[0]}; }
        };
    }

    static final double MU = 3.986004418e14;

    static OrdinaryDifferentialEquation kepler() {
        return new OrdinaryDifferentialEquation() {
            public int getDimension() { return 6; }
            public double[] computeDerivatives(double t, double[] y) {
                double r = Math.sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
                double k = -MU / (r * r * r);
                return new double[] {y[3], y[4], y[5], k * y[0], k * y[1], k * y[2]};
            }
        };
    }

    static String odeCase(String label, String method, double[] y0, double t1, ODEIntegrator integ,
                          OrdinaryDifferentialEquation eq, String tol) {
        ODEStateAndDerivative end = integ.integrate(eq, new ODEState(0.0, y0), t1);
        return "{\"label\": " + str(label) + ", \"method\": " + str(method) + ", \"t0\": 0.0, \"t1\": " + num(t1)
            + ", \"y0\": " + arr(y0) + ", \"y1\": " + arr(end.getPrimaryState())
            + ", \"tolerance\": " + tol + "}";
    }

    /** Detects h = 0 while h is decreasing and applies a bounce or stops. */
    static final class GroundDetector implements ODEEventDetector {
        private final ODEEventHandler handler;
        private final BracketedUnivariateSolver<UnivariateFunction> solver;
        GroundDetector(double threshold, ODEEventHandler handler) {
            this.handler = handler;
            this.solver = new BracketingNthOrderBrentSolver(threshold, 5);
        }
        public AdaptableInterval getMaxCheckInterval() { return AdaptableInterval.of(Double.POSITIVE_INFINITY); }
        public int getMaxIterationCount() { return 100; }
        public BracketedUnivariateSolver<UnivariateFunction> getSolver() { return solver; }
        public ODEEventHandler getHandler() { return handler; }
        public double g(ODEStateAndDerivative s) { return s.getPrimaryState()[0]; }
    }

    static void ode(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        double[] sho = {1.0, 0.0};
        // Same algorithm, fixed step: results agree to rounding.
        cases.add(odeCase("oscillator, fixed step 0.01", "rk4", sho, 10.0,
            new ClassicalRungeKuttaIntegrator(0.01), oscillator(), "{\"abs\": [1e-11, 1e-11]}"));
        // Adaptive methods: step selection differs, so only accuracy-level agreement is expected.
        cases.add(odeCase("oscillator, rtol 1e-12 atol 1e-12", "dp853", sho, 10.0,
            new DormandPrince853Integrator(1e-9, 1.0, 1e-12, 1e-12), oscillator(), "{\"abs\": [1e-9, 1e-9]}"));
        cases.add(odeCase("oscillator, rtol 1e-9 atol 1e-9", "dp54", sho, 10.0,
            new DormandPrince54Integrator(1e-9, 1.0, 1e-9, 1e-9), oscillator(), "{\"abs\": [1e-6, 1e-6]}"));

        double a = 7.0e6;
        double e = 0.1;
        double rp = a * (1.0 - e);
        double vp = Math.sqrt(MU * (1.0 + e) / rp);
        double period = 2.0 * Math.PI * Math.sqrt(a * a * a / MU);
        double[] kep = {rp, 0.0, 0.0, 0.0, vp, 0.0};
        double[] atol = {1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-9};
        double[] rtol = {1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12};
        cases.add(odeCase("Kepler a=7000 km e=0.1, 10 orbits", "dp853", kep, 10.0 * period,
            new DormandPrince853Integrator(1e-3, 1000.0, atol, rtol), kepler(),
            "{\"abs\": [0.05, 0.05, 0.05, 1e-4, 1e-4, 1e-4]}"));

        // Events.
        double g0 = 9.80665;
        OrdinaryDifferentialEquation ball = new OrdinaryDifferentialEquation() {
            public int getDimension() { return 2; }
            public double[] computeDerivatives(double t, double[] y) { return new double[] {y[1], -g0}; }
        };
        double[] start = {10.0, 1.0};

        // Stop at impact.
        final double[] hit = new double[1];
        ODEEventHandler stop = new ODEEventHandler() {
            public Action eventOccurred(ODEStateAndDerivative s, ODEEventDetector d, boolean increasing) {
                if (increasing) {
                    return Action.CONTINUE;
                }
                hit[0] = s.getTime();
                return Action.STOP;
            }
        };
        DormandPrince853Integrator i1 = new DormandPrince853Integrator(1e-9, 1.0, 1e-12, 1e-12);
        i1.addEventDetector(new GroundDetector(1e-12, stop));
        ODEStateAndDerivative end1 = i1.integrate(ball, new ODEState(0.0, start), 5.0);
        cases.add("{\"label\": \"ball impact, stop\", \"method\": \"dp853\", \"kind\": \"event_stop\", \"y0\": "
            + arr(start) + ", \"g\": " + num(g0) + ", \"t_event\": " + num(hit[0]) + ", \"t_end\": "
            + num(end1.getTime()) + ", \"y_end\": " + arr(end1.getPrimaryState())
            + ", \"tolerance\": {\"abs_time\": 1e-9, \"abs_state\": 1e-8}}");

        // Bounce with restitution 0.8, run to t = 2 s.
        final List<Double> times = new ArrayList<>();
        ODEEventHandler bounce = new ODEEventHandler() {
            public Action eventOccurred(ODEStateAndDerivative s, ODEEventDetector d, boolean increasing) {
                if (increasing) {
                    return Action.CONTINUE;
                }
                times.add(s.getTime());
                return Action.RESET_STATE;
            }
            public ODEState resetState(ODEEventDetector d, ODEStateAndDerivative s) {
                double[] y = s.getPrimaryState();
                return new ODEState(s.getTime(), new double[] {y[0], -0.8 * y[1]});
            }
        };
        DormandPrince853Integrator i2 = new DormandPrince853Integrator(1e-9, 1.0, 1e-12, 1e-12);
        i2.addEventDetector(new GroundDetector(1e-12, bounce));
        ODEStateAndDerivative end2 = i2.integrate(ball, new ODEState(0.0, start), 2.0);
        double[] tv = new double[times.size()];
        for (int i = 0; i < tv.length; i++) {
            tv[i] = times.get(i);
        }
        cases.add("{\"label\": \"ball bounce, restitution 0.8\", \"method\": \"dp853\", \"kind\": \"event_reset\", \"y0\": "
            + arr(start) + ", \"g\": " + num(g0) + ", \"restitution\": 0.8, \"t1\": 2.0, \"event_times\": " + arr(tv)
            + ", \"y1\": " + arr(end2.getPrimaryState())
            + ", \"tolerance\": {\"abs_time\": 1e-9, \"abs_state\": 1e-8}}");

        write(dir, "ode.json",
              "ClassicalRungeKuttaIntegrator, DormandPrince54Integrator, DormandPrince853Integrator, ODEEventDetector",
              "{\"mu_m3_s2\": 3.986004418e14, \"kepler\": \"perigee start, a = 7e6 m, e = 0.1, 10 orbits\", "
                  + "\"adaptive\": \"Hipparchus constructor (minStep, maxStep, absTol, relTol)\", "
                  + "\"event_threshold_s\": 1e-12, \"event_solver\": \"BracketingNthOrderBrentSolver order 5\"}",
              "{\"note\": \"see the tolerance of each case\"}",
              strs("Adaptive step-size control differs between Hipparchus and Laskin, so final states agree to the solver accuracy, not to rounding. Case tolerances reflect that.",
                   "The fixed-step RK4 case uses the same algorithm and step, so it agrees to rounding.",
                   "Event times are compared to 1e-9 s. Each library locates the root inside its own time tolerance."),
              cases);
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: ReferenceGenerator OUTPUT_DIR");
        }
        Path dir = Paths.get(args[0]);
        linalg(dir);
        diff(dir);
        roots(dir);
        ode(dir);
        System.out.println("Wrote reference data for Hipparchus " + VERSION + " to " + dir);
    }
}
