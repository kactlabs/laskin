import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.hipparchus.analysis.MultivariateFunction;
import org.hipparchus.analysis.UnivariateFunction;
import org.hipparchus.distribution.continuous.BetaDistribution;
import org.hipparchus.distribution.continuous.ExponentialDistribution;
import org.hipparchus.distribution.continuous.FDistribution;
import org.hipparchus.distribution.continuous.GammaDistribution;
import org.hipparchus.distribution.continuous.LogNormalDistribution;
import org.hipparchus.distribution.continuous.NormalDistribution;
import org.hipparchus.distribution.continuous.TDistribution;
import org.hipparchus.distribution.continuous.UniformRealDistribution;
import org.hipparchus.distribution.continuous.ChiSquaredDistribution;
import org.hipparchus.distribution.RealDistribution;
import org.hipparchus.filtering.kalman.KalmanSmoother;
import org.hipparchus.filtering.kalman.Measurement;
import org.hipparchus.filtering.kalman.ProcessEstimate;
import org.hipparchus.filtering.kalman.extended.ExtendedKalmanFilter;
import org.hipparchus.filtering.kalman.extended.NonLinearEvolution;
import org.hipparchus.filtering.kalman.extended.NonLinearProcess;
import org.hipparchus.filtering.kalman.linear.LinearEvolution;
import org.hipparchus.filtering.kalman.linear.LinearKalmanFilter;
import org.hipparchus.filtering.kalman.linear.LinearProcess;
import org.hipparchus.filtering.kalman.unscented.UnscentedEvolution;
import org.hipparchus.filtering.kalman.unscented.UnscentedKalmanFilter;
import org.hipparchus.filtering.kalman.unscented.UnscentedProcess;
import org.hipparchus.fitting.HarmonicCurveFitter;
import org.hipparchus.fitting.PolynomialCurveFitter;
import org.hipparchus.fitting.WeightedObservedPoints;
import org.hipparchus.linear.Array2DRowRealMatrix;
import org.hipparchus.linear.ArrayRealVector;
import org.hipparchus.linear.QRDecomposer;
import org.hipparchus.linear.DiagonalMatrix;
import org.hipparchus.linear.MatrixUtils;
import org.hipparchus.linear.RealMatrix;
import org.hipparchus.linear.RealVector;
import org.hipparchus.optim.InitialGuess;
import org.hipparchus.optim.MaxEval;
import org.hipparchus.optim.MaxIter;
import org.hipparchus.optim.PointValuePair;
import org.hipparchus.optim.SimpleBounds;
import org.hipparchus.optim.SimpleValueChecker;
import org.hipparchus.optim.linear.LinearConstraint;
import org.hipparchus.optim.linear.LinearConstraintSet;
import org.hipparchus.optim.linear.LinearObjectiveFunction;
import org.hipparchus.optim.linear.NonNegativeConstraint;
import org.hipparchus.optim.linear.Relationship;
import org.hipparchus.optim.linear.SimplexSolver;
import org.hipparchus.optim.nonlinear.scalar.GoalType;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunction;
import org.hipparchus.optim.nonlinear.scalar.ObjectiveFunctionGradient;
import org.hipparchus.optim.nonlinear.scalar.gradient.NonLinearConjugateGradientOptimizer;
import org.hipparchus.optim.nonlinear.scalar.noderiv.CMAESOptimizer;
import org.hipparchus.optim.nonlinear.scalar.noderiv.NelderMeadSimplex;
import org.hipparchus.optim.nonlinear.scalar.noderiv.SimplexOptimizer;
import org.hipparchus.optim.nonlinear.vector.constrained.LagrangeSolution;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearEqualityConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.LinearInequalityConstraint;
import org.hipparchus.optim.nonlinear.vector.constrained.QuadraticFunction;
import org.hipparchus.optim.nonlinear.vector.constrained.SQPOptimizerS2;
import org.hipparchus.optim.nonlinear.vector.constrained.SQPOption;
import org.hipparchus.optim.nonlinear.vector.leastsquares.GaussNewtonOptimizer;
import org.hipparchus.optim.nonlinear.vector.leastsquares.EvaluationRmsChecker;
import org.hipparchus.optim.nonlinear.vector.leastsquares.LeastSquaresBuilder;
import org.hipparchus.optim.nonlinear.vector.leastsquares.LeastSquaresOptimizer;
import org.hipparchus.optim.nonlinear.vector.leastsquares.LeastSquaresProblem;
import org.hipparchus.optim.nonlinear.vector.leastsquares.LevenbergMarquardtOptimizer;
import org.hipparchus.optim.nonlinear.vector.leastsquares.MultivariateJacobianFunction;
import org.hipparchus.optim.univariate.BrentOptimizer;
import org.hipparchus.optim.univariate.SearchInterval;
import org.hipparchus.optim.univariate.UnivariateObjectiveFunction;
import org.hipparchus.optim.univariate.UnivariatePointValuePair;
import org.hipparchus.random.MersenneTwister;
import org.hipparchus.stat.correlation.Covariance;
import org.hipparchus.stat.correlation.PearsonsCorrelation;
import org.hipparchus.stat.descriptive.DescriptiveStatistics;
import org.hipparchus.stat.descriptive.StreamingStatistics;
import org.hipparchus.stat.inference.ChiSquareTest;
import org.hipparchus.stat.inference.KolmogorovSmirnovTest;
import org.hipparchus.stat.inference.TTest;
import org.hipparchus.stat.inference.WilcoxonSignedRankTest;
import org.hipparchus.stat.regression.SimpleRegression;
import org.hipparchus.util.MerweUnscentedTransform;
import org.hipparchus.util.Pair;

/**
 * Writes the Hipparchus 5.0 reference data for Requirements 7 to 10 (release v0.2).
 *
 * Every number in the output comes from a Hipparchus call made here. Only the inputs
 * (data sets, start points, noise values) are typed in. Usage: OdReferenceGenerator OUTPUT_DIR
 * It reuses the JSON helpers of ReferenceGenerator.
 */
public final class OdReferenceGenerator {
    static String num(double v) {
        return ReferenceGenerator.num(v);
    }

    static String arr(double[] v) {
        return ReferenceGenerator.arr(v);
    }

    static String mat(RealMatrix m) {
        return ReferenceGenerator.mat(m.getData());
    }

    static String arr(RealVector v) {
        return ReferenceGenerator.arr(v.toArray());
    }

    static double[][] rows(double[]... r) {
        return r;
    }

    // ------------------------------------------------------------------ Requirement 7
    /** The Hipparchus residuals are weighted, so the unweighted ones are rebuilt from the model. */
    static String lsqCase(String kind, String extra, LeastSquaresOptimizer.Optimum opt,
                          MultivariateJacobianFunction model, double[] target) {
        RealVector res = new ArrayRealVector(target).subtract(model.value(opt.getPoint()).getFirst());
        double ss = res.dotProduct(res);
        double rms = Math.sqrt(ss / res.getDimension());
        return "{\"kind\": " + ReferenceGenerator.str(kind) + ", " + extra
            + ", \"x\": " + arr(opt.getPoint())
            + ", \"covariance\": " + mat(opt.getCovariances(1e-14))
            + ", \"rms_unweighted\": " + num(rms) + "}";
    }

    static void lsq(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();

        // Linear weighted problem: b = A x, A columns 1, t, sin t.
        double[] t = {0, 1, 2, 3, 4, 5, 6, 7};
        double[] b = {1.31, 2.58, 3.05, 2.27, 1.84, 2.93, 4.41, 4.86};
        double[] w = {1, 2, 1, 4, 1, 2, 1, 3};
        double[][] a = new double[t.length][3];
        for (int i = 0; i < t.length; i++) {
            a[i][0] = 1.0;
            a[i][1] = t[i];
            a[i][2] = Math.sin(t[i]);
        }
        RealMatrix am = new Array2DRowRealMatrix(a);
        MultivariateJacobianFunction linModel = p -> new Pair<>(am.operate(p), am);
        LeastSquaresProblem lin = new LeastSquaresBuilder()
            .model(linModel)
            .target(b).weight(new DiagonalMatrix(w)).start(new double[3])
            .checker(new EvaluationRmsChecker(1e-15, 1e-15)).maxEvaluations(100).maxIterations(100).build();
        LeastSquaresOptimizer.Optimum o1 = new GaussNewtonOptimizer().optimize(lin);
        cases.add(lsqCase("linear",
            "\"a\": " + ReferenceGenerator.mat(a) + ", \"b\": " + arr(b) + ", \"weights\": " + arr(w)
                + ", \"method\": \"QR Gauss-Newton, one step\"", o1, linModel, b));

        // Nonlinear problem y = p0 exp(p1 t) + p2.
        double[] tn = {0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5};
        double[] yn = {3.52, 2.93, 2.48, 2.21, 1.93, 1.80, 1.62, 1.55, 1.48, 1.41};
        double[] start = {2.0, -0.5, 0.5};
        for (String method : new String[] {"lm", "gauss-newton"}) {
            MultivariateJacobianFunction nlModel = p -> {
                    double[] v = new double[tn.length];
                    double[][] jac = new double[tn.length][3];
                    for (int i = 0; i < tn.length; i++) {
                        double e = Math.exp(p.getEntry(1) * tn[i]);
                        v[i] = p.getEntry(0) * e + p.getEntry(2);
                        jac[i][0] = e;
                        jac[i][1] = p.getEntry(0) * tn[i] * e;
                        jac[i][2] = 1.0;
                    }
                    return new Pair<>(new ArrayRealVector(v), new Array2DRowRealMatrix(jac));
                };
            LeastSquaresBuilder builder = new LeastSquaresBuilder().model(nlModel)
                .target(yn).start(start).maxEvaluations(1000).maxIterations(1000);
            LeastSquaresOptimizer.Optimum o;
            if (method.equals("lm")) {
                o = new LevenbergMarquardtOptimizer()
                    .withCostRelativeTolerance(1e-15).withParameterRelativeTolerance(1e-15)
                    .withOrthoTolerance(1e-15).optimize(builder.build());
            } else {
                o = new GaussNewtonOptimizer().optimize(
                    builder.checker(new EvaluationRmsChecker(1e-15, 1e-15)).build());
            }
            cases.add(lsqCase("nonlinear",
                "\"model\": \"p0 exp(p1 t) + p2\", \"t\": " + arr(tn) + ", \"y\": " + arr(yn)
                    + ", \"x0\": " + arr(start) + ", \"method\": " + ReferenceGenerator.str(method), o, nlModel, yn));
        }

        // Weighted polynomial fit, degree 2, coefficients ascending.
        double[] tp = {-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.5};
        double[] yp = {4.9, 1.6, 0.7, 0.9, 1.8, 5.3, 11.4, 25.2};
        double[] wp = {1, 1, 2, 2, 1, 3, 1, 0.5};
        WeightedObservedPoints pts = new WeightedObservedPoints();
        for (int i = 0; i < tp.length; i++) {
            pts.add(wp[i], tp[i], yp[i]);
        }
        double[] coef = PolynomialCurveFitter.create(2).withMaxIterations(1000).fit(pts.toList());
        cases.add("{\"kind\": \"polynomial\", \"degree\": 2, \"t\": " + arr(tp) + ", \"y\": " + arr(yp)
            + ", \"weights\": " + arr(wp) + ", \"coefficients\": " + arr(coef) + "}");

        // Harmonic fit y = a cos(omega t + phi); Hipparchus estimates omega too.
        double[] th = {0.0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8, 5.2};
        double[] noise = {0.05, -0.08, 0.11, -0.03, 0.07, -0.12, 0.02, 0.09, -0.06, 0.04, -0.10, 0.08, -0.02, 0.06};
        double[] yh = new double[th.length];
        for (int i = 0; i < th.length; i++) {
            yh[i] = 2.0 * Math.cos(1.3 * th[i] + 0.4) + noise[i];
        }
        WeightedObservedPoints hp = new WeightedObservedPoints();
        for (int i = 0; i < th.length; i++) {
            hp.add(th[i], yh[i]);
        }
        double[] h = HarmonicCurveFitter.create().withStartPoint(new double[] {1.8, 1.25, 0.3})
            .withMaxIterations(1000).fit(hp.toList());
        cases.add("{\"kind\": \"harmonic\", \"t\": " + arr(th) + ", \"y\": " + arr(yh)
            + ", \"start\": [1.8, 1.25, 0.3], \"amplitude\": " + num(h[0]) + ", \"omega\": " + num(h[1])
            + ", \"phase\": " + num(h[2]) + "}");

        ReferenceGenerator.write(dir, "lsq.json",
            "LevenbergMarquardtOptimizer, GaussNewtonOptimizer (QR), PolynomialCurveFitter, HarmonicCurveFitter",
            "{\"lm\": \"cost, parameter and orthogonality tolerance 1e-15\", "
                + "\"gauss_newton\": \"EvaluationRmsChecker(1e-15, 1e-15), QR decomposer\", "
                + "\"max_iterations\": 1000, \"covariance_singularity_threshold\": 1e-14, "
                + "\"fitters\": \"PolynomialCurveFitter.create(2), HarmonicCurveFitter with start point\"}",
            "{\"linear\": {\"abs\": 1e-9}, \"nonlinear\": {\"abs\": 1e-6, \"rel\": 1e-6}, "
                + "\"covariance_rel\": 1e-5, \"polynomial\": {\"abs\": 1e-8}, \"harmonic\": {\"abs\": 1e-6}}",
            ReferenceGenerator.strs(
                "Hipparchus covariance is (J^T W J)^-1 and is compared without scaling by the residual variance.",
                "Laskin rms is unweighted, so the reference rms is computed here from Hipparchus residuals without weights.",
                "Hipparchus estimates the harmonic frequency. Laskin takes it as input, so the test passes the Hipparchus frequency and compares amplitude and phase.",
                "Iteration counts are not compared; they differ between implementations."),
            cases);
    }

    // ------------------------------------------------------------------ Requirement 8
    record Meas(double time, RealVector value, RealMatrix covariance) implements Measurement {
        @Override public double getTime() { return time; }
        @Override public RealVector getValue() { return value; }
        @Override public RealMatrix getCovariance() { return covariance; }
    }

    static String estimate(ProcessEstimate e, ProcessEstimate predicted) {
        StringBuilder sb = new StringBuilder("{\"t\": " + num(e.getTime()));
        sb.append(", \"predicted_state\": ").append(arr(predicted.getState()));
        sb.append(", \"predicted_covariance\": ").append(mat(predicted.getCovariance()));
        sb.append(", \"state\": ").append(arr(e.getState()));
        sb.append(", \"covariance\": ").append(mat(e.getCovariance()));
        if (e.getInnovationCovariance() != null) {
            sb.append(", \"innovation_covariance\": ").append(mat(e.getInnovationCovariance()));
        }
        return sb.append("}").toString();
    }

    static String estimates(List<ProcessEstimate> list, List<ProcessEstimate> predicted) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < list.size(); i++) {
            sb.append(i == 0 ? "" : ", ").append(estimate(list.get(i), predicted.get(i)));
        }
        return sb.append("]").toString();
    }

    static String smoothed(List<ProcessEstimate> list) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < list.size(); i++) {
            ProcessEstimate e = list.get(i);
            sb.append(i == 0 ? "" : ", ").append("{\"t\": ").append(num(e.getTime()))
                .append(", \"state\": ").append(arr(e.getState()))
                .append(", \"covariance\": ").append(mat(e.getCovariance())).append("}");
        }
        return sb.append("]").toString();
    }

    /** Constant-velocity model with continuous white-noise acceleration. */
    static RealMatrix cvTransition(double dt) {
        return MatrixUtils.createRealMatrix(new double[][] {{1, dt}, {0, 1}});
    }

    static RealMatrix cvNoise(double dt, double q) {
        return MatrixUtils.createRealMatrix(new double[][] {
            {q * dt * dt * dt / 3.0, q * dt * dt / 2.0}, {q * dt * dt / 2.0, q * dt}});
    }

    static String linearFilterCase(Path dir) {
        double[] times = {1.0, 2.0, 3.5, 4.0, 6.0, 7.0};
        double[] z = {1.22, 2.07, 3.71, 4.10, 6.32, 6.95};
        double q = 0.02;
        double r = 0.25;
        RealMatrix hMat = MatrixUtils.createRealMatrix(new double[][] {{1.0, 0.0}});
        double[] prevTime = {0.0};
        LinearProcess<Meas> process = m -> {
            double dt = m.getTime() - prevTime[0];
            prevTime[0] = m.getTime();
            return new LinearEvolution(cvTransition(dt), null, null, cvNoise(dt, q), hMat);
        };
        RealVector x0 = new ArrayRealVector(new double[] {0.0, 1.0});
        RealMatrix p0 = MatrixUtils.createRealMatrix(new double[][] {{1.0, 0.0}, {0.0, 0.5}});
        LinearKalmanFilter<Meas> kf = new LinearKalmanFilter<>(
            new QRDecomposer(1e-15), process, new ProcessEstimate(0.0, x0, p0));
        KalmanSmoother smoother = new KalmanSmoother(new QRDecomposer(1e-15));
        kf.setObserver(smoother);
        List<ProcessEstimate> corrected = new ArrayList<>();
        List<ProcessEstimate> predicted = new ArrayList<>();
        for (int i = 0; i < times.length; i++) {
            Meas m = new Meas(times[i], new ArrayRealVector(new double[] {z[i]}),
                MatrixUtils.createRealMatrix(new double[][] {{r}}));
            corrected.add(kf.estimationStep(m));
            predicted.add(kf.getPredicted());
        }
        return "{\"kind\": \"kf\", \"times\": " + arr(times) + ", \"z\": " + arr(z) + ", \"q\": " + num(q)
            + ", \"r\": " + num(r) + ", \"x0\": " + arr(x0) + ", \"p0\": " + mat(p0)
            + ", \"steps\": " + estimates(corrected, predicted)
            + ", \"smoothed\": " + smoothed(smoother.backwardsSmooth()) + "}";
    }

    static double[] planarState(double[] x, double dt) {
        return new double[] {x[0] + dt * x[2], x[1] + dt * x[3], x[2], x[3]};
    }

    static RealVector rangeBearing(RealVector x) {
        return new ArrayRealVector(new double[] {Math.hypot(x.getEntry(0), x.getEntry(1)),
            Math.atan2(x.getEntry(1), x.getEntry(0))});
    }

    static RealMatrix planarTransition(double dt) {
        return MatrixUtils.createRealMatrix(new double[][] {
            {1, 0, dt, 0}, {0, 1, 0, dt}, {0, 0, 1, 0}, {0, 0, 0, 1}});
    }

    static RealMatrix planarNoise(double dt, double q) {
        double a = q * dt * dt * dt / 3.0;
        double b = q * dt * dt / 2.0;
        double c = q * dt;
        return MatrixUtils.createRealMatrix(new double[][] {
            {a, 0, b, 0}, {0, a, 0, b}, {b, 0, c, 0}, {0, b, 0, c}});
    }

    static RealMatrix rangeBearingJacobian(RealVector x) {
        double px = x.getEntry(0);
        double py = x.getEntry(1);
        double r2 = px * px + py * py;
        double r = Math.sqrt(r2);
        return MatrixUtils.createRealMatrix(new double[][] {
            {px / r, py / r, 0, 0}, {-py / r2, px / r2, 0, 0}});
    }

    static final double[] PLANAR_TIMES = {1.0, 2.0, 3.0, 4.5, 5.0, 6.0};
    static final double[][] PLANAR_Z = {
        {10.93, 0.4871}, {11.41, 0.4602}, {11.92, 0.4388}, {12.78, 0.4013}, {13.10, 0.3894}, {13.67, 0.3620}};
    static final double PLANAR_Q = 0.01;
    static final double[] PLANAR_X0 = {10.0, 4.5, 0.6, 0.1};

    static RealMatrix planarP0() {
        return MatrixUtils.createRealMatrix(new double[][] {{1.0, 0, 0, 0}, {0, 1.0, 0, 0}, {0, 0, 0.25, 0}, {0, 0, 0, 0.25}});
    }

    static RealMatrix planarR() {
        return MatrixUtils.createRealMatrix(new double[][] {{0.04, 0}, {0, 1e-4}});
    }

    static String extendedFilterCase() {
        double[] prevTime = {0.0};
        NonLinearProcess<Meas> process = new NonLinearProcess<>() {
            @Override
            public NonLinearEvolution getEvolution(double previousTime, RealVector previousState, Meas m) {
                double dt = m.getTime() - previousTime;
                RealMatrix f = planarTransition(dt);
                RealVector pred = f.operate(previousState);
                return new NonLinearEvolution(m.getTime(), pred, f, planarNoise(dt, PLANAR_Q),
                    rangeBearingJacobian(pred));
            }

            @Override
            public RealVector getInnovation(Meas m, NonLinearEvolution evolution, RealMatrix s) {
                return m.getValue().subtract(rangeBearing(evolution.getCurrentState()));
            }
        };
        RealVector x0 = new ArrayRealVector(PLANAR_X0);
        ExtendedKalmanFilter<Meas> ekf = new ExtendedKalmanFilter<>(
            new QRDecomposer(1e-15), process, new ProcessEstimate(0.0, x0, planarP0()));
        KalmanSmoother smoother = new KalmanSmoother(new QRDecomposer(1e-15));
        ekf.setObserver(smoother);
        List<ProcessEstimate> corrected = new ArrayList<>();
        List<ProcessEstimate> predicted = new ArrayList<>();
        for (int i = 0; i < PLANAR_TIMES.length; i++) {
            corrected.add(ekf.estimationStep(new Meas(PLANAR_TIMES[i], new ArrayRealVector(PLANAR_Z[i]), planarR())));
            predicted.add(ekf.getPredicted());
        }
        return "{\"kind\": \"ekf\", " + planarInputs(x0) + ", \"steps\": " + estimates(corrected, predicted)
            + ", \"smoothed\": " + smoothed(smoother.backwardsSmooth()) + "}";
    }

    static String planarInputs(RealVector x0) {
        return "\"times\": " + arr(PLANAR_TIMES) + ", \"z\": " + ReferenceGenerator.mat(PLANAR_Z)
            + ", \"q\": " + num(PLANAR_Q) + ", \"x0\": " + arr(x0) + ", \"p0\": " + mat(planarP0())
            + ", \"r\": " + mat(planarR());
    }

    static String unscentedFilterCase(double alpha, double beta, double kappa) {
        UnscentedProcess<Meas> process = new UnscentedProcess<>() {
            @Override
            public UnscentedEvolution getEvolution(double previousTime, RealVector[] sigma, Meas m) {
                double dt = m.getTime() - previousTime;
                RealMatrix f = planarTransition(dt);
                RealVector[] out = new RealVector[sigma.length];
                for (int i = 0; i < sigma.length; i++) {
                    out[i] = f.operate(sigma[i]);
                }
                return new UnscentedEvolution(m.getTime(), out);
            }

            @Override
            public RealMatrix getProcessNoiseMatrix(double previousTime, RealVector predictedState, Meas m) {
                return planarNoise(m.getTime() - previousTime, PLANAR_Q);
            }

            @Override
            public RealVector[] getPredictedMeasurements(RealVector[] predictedSigma, Meas m) {
                RealVector[] out = new RealVector[predictedSigma.length];
                for (int i = 0; i < out.length; i++) {
                    out[i] = rangeBearing(predictedSigma[i]);
                }
                return out;
            }

            @Override
            public RealVector getInnovation(Meas m, RealVector predictedMeasurement, RealVector predictedState,
                                            RealMatrix innovationCovariance) {
                return m.getValue().subtract(predictedMeasurement);
            }
        };
        RealVector x0 = new ArrayRealVector(PLANAR_X0);
        UnscentedKalmanFilter<Meas> ukf = new UnscentedKalmanFilter<>(
            new QRDecomposer(1e-15), process, new ProcessEstimate(0.0, x0, planarP0()),
            new MerweUnscentedTransform(4, alpha, beta, kappa));
        List<ProcessEstimate> corrected = new ArrayList<>();
        List<ProcessEstimate> predicted = new ArrayList<>();
        for (int i = 0; i < PLANAR_TIMES.length; i++) {
            corrected.add(ukf.estimationStep(new Meas(PLANAR_TIMES[i], new ArrayRealVector(PLANAR_Z[i]), planarR())));
            predicted.add(ukf.getPredicted());
        }
        return "{\"kind\": \"ukf\", " + planarInputs(x0) + ", \"alpha\": " + num(alpha) + ", \"beta\": " + num(beta)
            + ", \"kappa\": " + num(kappa) + ", \"steps\": " + estimates(corrected, predicted) + "}";
    }

    static void filters(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        cases.add(linearFilterCase(dir));
        cases.add(extendedFilterCase());
        cases.add(unscentedFilterCase(1.0, 2.0, 0.0));
        cases.add(unscentedFilterCase(0.5, 2.0, 1.0));
        ReferenceGenerator.write(dir, "filter.json",
            "LinearKalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter (MerweUnscentedTransform), KalmanSmoother",
            "{\"decomposer\": \"QRDecomposer(1e-15)\", \"kf_model\": \"constant velocity, non-uniform steps, Q = q [[dt^3/3, dt^2/2], [dt^2/2, dt]]\", "
                + "\"ekf_ukf_model\": \"planar constant velocity, range and bearing from the origin\", "
                + "\"initial_time\": 0.0, \"ukf\": \"two parameter sets (alpha, beta, kappa)\"}",
            "{\"kf\": {\"rel\": 1e-9, \"abs\": 1e-12}, \"ekf\": {\"rel\": 1e-9, \"abs\": 1e-12}, "
                + "\"ukf\": {\"rel\": 1e-9, \"abs\": 1e-12}, \"smoother\": {\"rel\": 1e-9, \"abs\": 1e-12}}",
            ReferenceGenerator.strs(
                "Hipparchus updates covariances in the standard form. Laskin uses the Joseph form, so results agree to rounding error, not bit for bit.",
                "Hipparchus keeps predicted and corrected estimates at the measurement times; the test pairs them with the matching Laskin states.",
                "Hipparchus lists its own smoother output, one estimate per measurement time.",
                "The Hipparchus UKF builds sigma points from the lower Cholesky factor of the covariance. The Laskin UKF uses an eigendecomposition factor. Both are valid square roots, but with a nonlinear measurement they give different sigma points and different corrected states (about 1e-4 relative here). Only the first prediction, which does not depend on the square root because the transition is linear, is compared to 1e-9; the full-run comparison is a documented known difference, kept as a strict expected failure (owner decision: keep the eigendecomposition factor)."),
            cases);
    }

    // ------------------------------------------------------------------ Requirement 9
    static String distCase(String name, String params, RealDistribution d, double[] xs, double[] ps) {
        double[] pdf = new double[xs.length];
        double[] cdf = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            pdf[i] = d.density(xs[i]);
            cdf[i] = d.cumulativeProbability(xs[i]);
        }
        double[] ppf = new double[ps.length];
        for (int i = 0; i < ps.length; i++) {
            ppf[i] = d.inverseCumulativeProbability(ps[i]);
        }
        return "{\"kind\": \"distribution\", \"name\": " + ReferenceGenerator.str(name) + ", \"params\": " + params
            + ", \"x\": " + arr(xs) + ", \"pdf\": " + arr(pdf) + ", \"cdf\": " + arr(cdf)
            + ", \"p\": " + arr(ps) + ", \"ppf\": " + arr(ppf)
            + ", \"mean\": " + num(d.getNumericalMean()) + ", \"variance\": " + num(d.getNumericalVariance()) + "}";
    }

    static void stats(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();
        double[] ps = {0.05, 0.25, 0.5, 0.9, 0.99};

        cases.add(distCase("normal", "[1.5, 2.0]", new NormalDistribution(1.5, 2.0), new double[] {-3, 0, 1.5, 4, 7}, ps));
        cases.add(distCase("uniform", "[-1.0, 3.0]", new UniformRealDistribution(-1.0, 3.0), new double[] {-0.5, 0, 1, 2.5}, ps));
        cases.add(distCase("exponential", "[2.5]", new ExponentialDistribution(2.5), new double[] {0.1, 1, 2.5, 6}, ps));
        cases.add(distCase("lognormal", "[0.3, 0.6]", new LogNormalDistribution(0.3, 0.6), new double[] {0.2, 1, 1.35, 3, 6}, ps));
        cases.add(distCase("gamma", "[2.5, 1.5]", new GammaDistribution(2.5, 1.5), new double[] {0.3, 1, 3, 6, 12}, ps));
        cases.add(distCase("beta", "[2.0, 5.0]", new BetaDistribution(2.0, 5.0), new double[] {0.05, 0.2, 0.5, 0.8}, ps));
        cases.add(distCase("student_t", "[7.0]", new TDistribution(7.0), new double[] {-3, -1, 0, 0.5, 2.5}, ps));
        cases.add(distCase("chi_squared", "[4.0]", new ChiSquaredDistribution(4.0), new double[] {0.5, 2, 4, 9, 15}, ps));
        cases.add(distCase("f_distribution", "[5.0, 12.0]", new FDistribution(5.0, 12.0), new double[] {0.3, 1, 2, 4.5}, ps));

        // Descriptive statistics of one sample.
        double[] x = {4.2, 5.1, 3.8, 6.6, 5.9, 4.7, 7.3, 5.5, 4.9, 6.1, 3.4, 5.0};
        DescriptiveStatistics ds = new DescriptiveStatistics(x);
        cases.add("{\"kind\": \"describe\", \"x\": " + arr(x) + ", \"n\": " + ds.getN() + ", \"mean\": " + num(ds.getMean())
            + ", \"variance\": " + num(ds.getVariance()) + ", \"std\": " + num(ds.getStandardDeviation())
            + ", \"skewness\": " + num(ds.getSkewness()) + ", \"kurtosis\": " + num(ds.getKurtosis())
            + ", \"min\": " + num(ds.getMin()) + ", \"max\": " + num(ds.getMax()) + "}");

        // Covariance, correlation, regression on paired data.
        double[][] data = {{1.0, 2.1, 0.5}, {2.0, 3.9, 0.1}, {3.0, 6.2, 0.9}, {4.0, 8.1, 0.4},
            {5.0, 9.8, 0.8}, {6.0, 12.3, 0.2}, {7.0, 13.8, 0.7}};
        RealMatrix dm = MatrixUtils.createRealMatrix(data);
        SimpleRegression reg = new SimpleRegression();
        for (double[] row : data) {
            reg.addData(row[0], row[1]);
        }
        cases.add("{\"kind\": \"covariance\", \"data\": " + ReferenceGenerator.mat(data)
            + ", \"covariance\": " + mat(new Covariance(dm).getCovarianceMatrix())
            + ", \"correlation\": " + mat(new PearsonsCorrelation(dm).getCorrelationMatrix())
            + ", \"slope\": " + num(reg.getSlope()) + ", \"intercept\": " + num(reg.getIntercept())
            + ", \"rvalue\": " + num(reg.getR()) + ", \"pvalue\": " + num(reg.getSignificance())
            + ", \"slope_stderr\": " + num(reg.getSlopeStdErr())
            + ", \"intercept_stderr\": " + num(reg.getInterceptStdErr()) + "}");

        // Streaming statistics: two chunks merged.
        double[] c1 = Arrays.copyOfRange(x, 0, 5);
        double[] c2 = Arrays.copyOfRange(x, 5, x.length);
        StreamingStatistics s1 = new StreamingStatistics();
        StreamingStatistics s2 = new StreamingStatistics();
        for (double v : c1) {
            s1.addValue(v);
        }
        for (double v : c2) {
            s2.addValue(v);
        }
        s1.aggregate(s2);
        cases.add("{\"kind\": \"streaming\", \"chunk1\": " + arr(c1) + ", \"chunk2\": " + arr(c2)
            + ", \"n\": " + s1.getN() + ", \"mean\": " + num(s1.getMean()) + ", \"variance\": " + num(s1.getVariance()) + "}");

        // Tests.
        TTest tt = new TTest();
        double[] y = {5.8, 6.4, 5.2, 7.1, 6.0, 6.9, 5.7, 6.6};
        double[] px = Arrays.copyOfRange(x, 0, 8);
        cases.add("{\"kind\": \"t_test\", \"x\": " + arr(x) + ", \"y\": " + arr(y) + ", \"popmean\": 5.0"
            + ", \"one_sample\": {\"statistic\": " + num(tt.t(5.0, x)) + ", \"pvalue\": " + num(tt.tTest(5.0, x)) + "}"
            + ", \"welch\": {\"statistic\": " + num(tt.t(x, y)) + ", \"pvalue\": " + num(tt.tTest(x, y)) + "}"
            + ", \"pooled\": {\"statistic\": " + num(tt.homoscedasticT(x, y)) + ", \"pvalue\": " + num(tt.homoscedasticTTest(x, y)) + "}"
            + ", \"paired_x\": " + arr(px) + ", \"paired\": {\"statistic\": " + num(tt.pairedT(px, y))
            + ", \"pvalue\": " + num(tt.pairedTTest(px, y)) + "}}");

        ChiSquareTest cs = new ChiSquareTest();
        long[] observed = {18, 22, 31, 29};
        double[] expected = {25.0, 25.0, 25.0, 25.0};
        cases.add("{\"kind\": \"chi_squared_test\", \"observed\": [18, 22, 31, 29], \"expected\": " + arr(expected)
            + ", \"statistic\": " + num(cs.chiSquare(expected, observed)) + ", \"pvalue\": "
            + num(cs.chiSquareTest(expected, observed)) + ", \"df\": 3}");

        KolmogorovSmirnovTest ks = new KolmogorovSmirnovTest();
        NormalDistribution nd = new NormalDistribution(5.0, 1.5);
        double[] y2 = {3.1, 4.4, 5.2, 6.8, 7.7, 5.85, 4.0, 6.3};  // no value shared with x: ties change the Hipparchus p-value
        cases.add("{\"kind\": \"ks_test\", \"x\": " + arr(x) + ", \"normal\": [5.0, 1.5]"
            + ", \"one_sample\": {\"statistic\": " + num(ks.kolmogorovSmirnovStatistic(nd, x))
            + ", \"pvalue\": " + num(ks.kolmogorovSmirnovTest(nd, x, false)) + "}"
            + ", \"y\": " + arr(y2) + ", \"two_sample\": {\"statistic\": " + num(ks.kolmogorovSmirnovStatistic(x, y2))
            + ", \"pvalue\": " + num(ks.kolmogorovSmirnovTest(x, y2, false)) + "}}");

        WilcoxonSignedRankTest wt = new WilcoxonSignedRankTest();
        double[] wx = {1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30};
        double[] wy = {0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29};
        cases.add("{\"kind\": \"wilcoxon_test\", \"x\": " + arr(wx) + ", \"y\": " + arr(wy)
            + ", \"statistic_hipparchus\": " + num(wt.wilcoxonSignedRank(wx, wy))
            + ", \"pvalue_exact\": " + num(wt.wilcoxonSignedRankTest(wx, wy, true)) + "}");

        ReferenceGenerator.write(dir, "stats.json",
            "Hipparchus distributions, DescriptiveStatistics, StreamingStatistics, Covariance, PearsonsCorrelation, SimpleRegression, TTest, ChiSquareTest, KolmogorovSmirnovTest, WilcoxonSignedRankTest",
            "{\"distribution_inverse_accuracy\": \"Hipparchus default, 1e-9 absolute\", \"ks_exact\": false, "
                + "\"wilcoxon_pvalue\": \"exact\", \"t_tests\": \"Welch, pooled and paired, two-sided\", "
                + "\"covariance\": \"unbiased, n - 1\"}",
            "{\"pdf_cdf\": {\"rel\": 1e-10, \"abs\": 1e-13}, \"ppf\": {\"abs\": 1e-8, \"rel\": 1e-8}, "
                + "\"moments\": {\"rel\": 1e-12}, \"tests\": {\"rel\": 1e-9, \"abs\": 1e-12}}",
            ReferenceGenerator.strs(
                "Hipparchus skewness and kurtosis are the unbiased estimators (G1, G2). Laskin returns the biased ones (g1, g2). The test converts Laskin values with the standard formulas before comparing.",
                "Hipparchus inverse cumulative probability is found by a solver with 1e-9 absolute accuracy, so the quantile tolerance is looser.",
                "Hipparchus has no F test for two variances, so the F test has no reference case.",
                "Random generators differ (Mersenne Twister against NumPy PCG64), so sampled values are not compared; Requirements 9.1 and 9.3 are covered by own tests.",
                "The Wilcoxon statistic of Hipparchus is compared with either signed-rank sum, as recorded by the test."),
            cases);
    }

    // ------------------------------------------------------------------ Requirement 10
    static String opt(String name, String extra, double[] x, double f) {
        return "{\"name\": " + ReferenceGenerator.str(name) + ", " + extra + ", \"x\": " + arr(x) + ", \"fun\": " + num(f) + "}";
    }

    static void optim(Path dir) throws IOException {
        List<String> cases = new ArrayList<>();

        // Brent, one dimension: f(x) = x^4 - 3x + 1, minimum at (3/4)^(1/3).
        UnivariateFunction f1 = v -> v * v * v * v - 3.0 * v + 1.0;
        UnivariatePointValuePair b = new BrentOptimizer(1e-12, 1e-14).optimize(
            new UnivariateObjectiveFunction(f1), GoalType.MINIMIZE, new SearchInterval(-1.0, 3.0, 0.5),
            new MaxEval(1000), new MaxIter(1000));
        cases.add(opt("brent", "\"function\": \"x^4 - 3x + 1\", \"bracket\": [-1.0, 3.0], \"start\": 0.5",
            new double[] {b.getPoint()}, b.getValue()));

        // Nelder-Mead on f = exp(x) - 2x + (y - x)^2, minimum at (ln 2, ln 2).
        MultivariateFunction f2 = p -> Math.exp(p[0]) - 2.0 * p[0] + (p[1] - p[0]) * (p[1] - p[0]);
        PointValuePair nm = new SimplexOptimizer(new SimpleValueChecker(1e-14, 1e-14)).optimize(
            new MaxEval(5000), new ObjectiveFunction(f2), GoalType.MINIMIZE, new InitialGuess(new double[] {1.5, -1.0}),
            new NelderMeadSimplex(new double[] {0.5, 0.5}));
        cases.add(opt("nelder-mead", "\"function\": \"exp(x) - 2x + (y - x)^2\", \"x0\": [1.5, -1.0]", nm.getPoint(), nm.getValue()));

        // Gradient method: Hipparchus has non-linear conjugate gradient, not BFGS. Its line search
        // stalls on non-quadratic test functions, so a strictly convex quadratic with a unique
        // minimum at (16/7, -18/7) is used: f = (x - 1)^2 + 2 (y + 2)^2 + x y.
        MultivariateFunction f3 = p -> (p[0] - 1.0) * (p[0] - 1.0) + 2.0 * (p[1] + 2.0) * (p[1] + 2.0) + p[0] * p[1];
        org.hipparchus.analysis.MultivariateVectorFunction g3 = p -> new double[] {
            2.0 * (p[0] - 1.0) + p[1], 4.0 * (p[1] + 2.0) + p[0]};
        org.hipparchus.optim.ConvergenceChecker<PointValuePair> gradientChecker = (iteration, previous, current) -> {
            double[] g = g3.value(current.getPoint());
            return Math.hypot(g[0], g[1]) < 1e-8;
        };
        PointValuePair cg = new NonLinearConjugateGradientOptimizer(
            NonLinearConjugateGradientOptimizer.Formula.POLAK_RIBIERE, gradientChecker, 1e-8, 1e-8, 1e-8).optimize(
            new MaxEval(10000), new ObjectiveFunctionGradient(g3), new ObjectiveFunction(f3), GoalType.MINIMIZE,
            new InitialGuess(new double[] {3.0, 2.0}));
        cases.add(opt("conjugate-gradient", "\"function\": \"(x-1)^2 + 2 (y+2)^2 + x y\", \"x0\": [3.0, 2.0]",
            cg.getPoint(), cg.getValue()));

        // Constrained quadratic: min 0.5 x'Px + q'x, x1 + x2 + x3 = 1, x1 - x2 >= 0.1, via SQP.
        double[][] pm = {{2, 0.5, 0}, {0.5, 3, 0.2}, {0, 0.2, 1}};
        double[] q = {-1.0, 0.5, -0.3};
        QuadraticFunction qf = new QuadraticFunction(pm, q, 0.0);
        LinearEqualityConstraint eq = new LinearEqualityConstraint(new double[][] {{1, 1, 1}}, new double[] {1.0});
        LinearInequalityConstraint ineq = new LinearInequalityConstraint(new double[][] {{1, -1, 0}}, new double[] {0.1});
        SQPOption options = new SQPOption();
        options.setMaxIteration(200);
        options.setEps(1e-12);
        LagrangeSolution sol = new SQPOptimizerS2().optimize(
            new MaxIter(200), new ObjectiveFunction(qf), eq, ineq, new InitialGuess(new double[] {0.3, 0.2, 0.5}), options);
        cases.add(opt("sqp", "\"p\": " + ReferenceGenerator.mat(pm) + ", \"q\": " + arr(q)
            + ", \"eq\": {\"a\": [[1, 1, 1]], \"b\": [1.0]}, \"ineq\": {\"a\": [[1, -1, 0]], \"lower\": [0.1]}, \"x0\": [0.3, 0.2, 0.5]",
            sol.getX().toArray(), sol.getValue()));

        // Linear program: min -3x - 5y, x <= 4, 2y <= 12, 3x + 2y <= 18, x, y >= 0.
        SimplexSolver lp = new SimplexSolver();
        PointValuePair lpr = lp.optimize(new MaxIter(100),
            new LinearObjectiveFunction(new double[] {-3.0, -5.0}, 0.0),
            new LinearConstraintSet(
                new LinearConstraint(new double[] {1, 0}, Relationship.LEQ, 4.0),
                new LinearConstraint(new double[] {0, 2}, Relationship.LEQ, 12.0),
                new LinearConstraint(new double[] {3, 2}, Relationship.LEQ, 18.0)),
            GoalType.MINIMIZE, new NonNegativeConstraint(true));
        cases.add(opt("linprog", "\"c\": [-3.0, -5.0], \"a_ub\": [[1, 0], [0, 2], [3, 2]], \"b_ub\": [4.0, 12.0, 18.0]",
            lpr.getPoint(), lpr.getValue()));

        // CMA-ES: f = sum (x_i - i)^2 + 0.1 x0 x1 from a box; random streams differ, so only the optimum is compared.
        MultivariateFunction f4 = p -> {
            double s = 0.0;
            for (int i = 0; i < p.length; i++) {
                s += (p[i] - (i + 1)) * (p[i] - (i + 1));
            }
            return s + 0.1 * p[0] * p[1];
        };
        CMAESOptimizer cma = new CMAESOptimizer(10000, 1e-14, true, 0, 10, new MersenneTwister(20240607L), false,
            new SimpleValueChecker(1e-14, 1e-14));
        PointValuePair cmaRes = cma.optimize(new MaxEval(200000), new ObjectiveFunction(f4), GoalType.MINIMIZE,
            new SimpleBounds(new double[] {-5, -5, -5}, new double[] {5, 5, 5}), new InitialGuess(new double[] {0.0, 0.0, 0.0}),
            new CMAESOptimizer.Sigma(new double[] {2.0, 2.0, 2.0}), new CMAESOptimizer.PopulationSize(12));
        cases.add(opt("cma-es", "\"function\": \"sum (x_i - i)^2 + 0.1 x0 x1, i = 1..3\", \"bounds\": [-5, 5], \"x0\": [0, 0, 0], \"sigma\": 2.0, \"seed\": 20240607",
            cmaRes.getPoint(), cmaRes.getValue()));

        ReferenceGenerator.write(dir, "optim.json",
            "BrentOptimizer, SimplexOptimizer with NelderMeadSimplex, NonLinearConjugateGradientOptimizer, SQPOptimizerS2, SimplexSolver, CMAESOptimizer",
            "{\"brent\": \"rel 1e-12, abs 1e-14\", \"nelder_mead\": \"SimpleValueChecker(1e-14, 1e-14), initial steps 0.5\", "
                + "\"conjugate_gradient\": \"Polak-Ribiere, stop when gradient norm < 1e-8, line search (1e-8, 1e-8, 1e-8)\", \"sqp\": \"SQPOptimizerS2, eps 1e-12\", "
                + "\"linprog\": \"SimplexSolver defaults, x >= 0\", \"cma_es\": \"MersenneTwister seed 20240607, population 12, sigma 2, active CMA\"}",
            "{\"brent\": {\"abs\": 1e-6}, \"nelder_mead\": {\"abs\": 1e-5}, \"conjugate_gradient\": {\"abs\": 1e-6}, "
                + "\"sqp\": {\"abs\": 1e-6}, \"linprog\": {\"abs\": 1e-9}, \"cma_es\": {\"abs\": 1e-5}}",
            ReferenceGenerator.strs(
                "Only the optimum is compared. Iteration and evaluation counts differ between implementations.",
                "Hipparchus has no BFGS. The conjugate-gradient case checks that Laskin BFGS reaches the same unique minimum; it does not check the same algorithm.",
                "Laskin SQP is SLSQP, Hipparchus SQP is SQPOptimizerS2. The problem is a strictly convex quadratic, so the optimum is unique.",
                "CMA-ES random streams differ between the libraries. Each run converges to the optimum of a unimodal function, and only that optimum is compared."),
            cases);
    }

    public static void main(String[] args) throws IOException {
        if (args.length != 1) {
            throw new IllegalArgumentException("usage: OdReferenceGenerator OUTPUT_DIR");
        }
        Path dir = Paths.get(args[0]);
        lsq(dir);
        filters(dir);
        stats(dir);
        optim(dir);
        System.out.println("Wrote v0.2 reference data for Hipparchus " + ReferenceGenerator.VERSION + " to " + dir);
    }
}
