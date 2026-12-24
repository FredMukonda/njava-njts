package njava.njts;

import java.util.*;
import njava.Out;
import njava.tseries.TS;

/** Unit root tests and the cointegration test of Johansen. */
final class Coint {
    private Coint() {}

    static MtsTable adf(MtsData z, int lags, String type) {
        Estim.clean(z);
        MtsTable t = new MtsTable("Augmented Dickey-Fuller tests").fact("null", "the series has a unit root").fact("regression", words(type) + ", " + (lags < 0 ? "lags by AIC" : lags + " lagged changes")).head("series", "statistic", "lags", "p-value", "crit. 5%", "verdict");
        for (int j = 0; j < z.k(); j++) {
            TS.Adf a = lags < 0 ? TS.adf(La.col(z.x, j), type) : TS.adf(La.col(z.x, j), type, lags);
            t.row(z.names[j], a.statistic(), a.lags(), a.pValue(), a.crit5(), a.rejectAt5() ? "stationary" : "unit root");
        }
        return t.read("p-values by MacKinnon. A series with a unit root should be differenced, or modelled with cointegration.");
    }

    private static String words(String type) { return switch (type.toLowerCase()) { case "n", "nc" -> "no constant"; case "ct" -> "constant and trend"; default -> "constant"; }; }

    /** Phillips-Perron test: y(t) on y(t-1) and deterministic terms, with a Bartlett long-run variance. */
    static MtsTable pp(MtsData z, String type, int lags) {
        Estim.clean(z);
        boolean ct = type.equalsIgnoreCase("ct");
        int n = z.T() - 1, L = lags < 0 ? (int) (4 * Math.pow(n / 100.0, 0.25)) : lags;
        double[] za = ct ? new double[]{-29.5, -21.8, -18.3} : new double[]{-20.7, -14.1, -11.3};
        MtsTable t = new MtsTable("Phillips-Perron tests").fact("null", "the series has a unit root").fact("regression", words(ct ? "ct" : "c") + ", " + L + " lags in the long-run variance").head("series", "Z-alpha", "crit. 5%", "Z-tau", "crit. 5% tau", "p-value", "verdict");
        for (int j = 0; j < z.k(); j++) {
            double[][] x = new double[n][ct ? 3 : 2], y = new double[n][1];
            for (int i = 0; i < n; i++) { x[i][0] = z.x[i][j]; x[i][1] = 1; if (ct) x[i][2] = i + 1 - n / 2.0; y[i][0] = z.x[i + 1][j]; }
            La.Ls o = La.ols(x, y);
            double[] e = La.col(o.res(), 0);
            double s2 = La.dot(e, e) / n, lr = s2, a = o.b()[0][0], my = 0;
            for (int l = 1; l <= L; l++) { double g = 0; for (int i = l; i < n; i++) g += e[i] * e[i - l]; lr += 2 * (1 - l / (L + 1.0)) * g / n; }
            double u2 = La.dot(e, e) / (n - x[0].length), se = Math.sqrt(u2 * o.xxi()[0][0]), m = u2 / (se * se);   // sum of squares of the lagged level after the deterministic terms
            double zt = Math.sqrt(s2 / lr) * (a - 1) / se - 0.5 * (lr - s2) / Math.sqrt(lr) * n / Math.sqrt(m), al = n * (a - 1) - 0.5 * (lr - s2) * n * (double) n / m;
            double[] c = ct ? new double[]{-3.41049, -4.3904, -9.036, -45.374} : new double[]{-2.86154, -2.8903, -4.234, -40.04};
            double crit = c[0] + c[1] / n + c[2] / n / n + c[3] / n / n / n, p = tauP(zt, ct);
            t.row(z.names[j], al, za[1], zt, crit, p, zt < crit ? "stationary" : "unit root");
        }
        return t.read("Unlike the Dickey-Fuller test, this one corrects for serial correlation without lagged changes.");
    }

    /** MacKinnon's (1994) approximation to the distribution of the Dickey-Fuller t statistic. */
    private static double tauP(double t, boolean ct) {
        double max = ct ? 0.7 : 2.74, min = ct ? -16.18 : -18.83, star = ct ? -2.89 : -1.61;
        double[] c = t <= star ? (ct ? new double[]{3.2512, 1.6047, 4.9588e-2} : new double[]{2.1659, 1.4412, 3.8269e-2}) : ct ? new double[]{2.5261, 0.61654, -0.37956, -0.060285} : new double[]{1.7339, 0.93202, -0.12745, -0.010368};
        if (t > max) return 1;
        if (t < min) return 0;
        double z = 0, p = 1;
        for (double v : c) { z += v * p; p *= t; }
        return new org.hipparchus.distribution.continuous.NormalDistribution(0, 1).cumulativeProbability(z);
    }

    /**
     * Mean and variance of the asymptotic trace statistic, and of the largest-eigenvalue statistic, for k - r = 1..10: simulated
     * for NJTS (60,000 draws of 1,500 steps). A gamma distribution with these moments gives the p-values.
     */
    private static final double[][][] MOMENTS = {
        {{3.042, 6.974, 3.042, 6.974}, {10.029, 18.859, 8.167, 13.368}, {20.995, 35.554, 13.366, 18.907}, {35.922, 58.897, 18.674, 24.636}, {54.780, 86.964, 24.048, 29.626}, {77.622, 122.148, 29.439, 34.635}, {104.444, 163.503, 34.900, 39.269}, {135.028, 206.753, 40.302, 43.183}, {169.845, 260.099, 45.835, 47.681}, {208.496, 317.254, 51.337, 51.542}},
        {{4.052, 6.928, 4.052, 6.928}, {12.045, 19.644, 8.980, 13.575}, {23.984, 37.930, 14.147, 19.363}, {39.885, 61.821, 19.417, 24.373}, {59.831, 93.687, 24.797, 30.087}, {83.645, 130.312, 30.195, 34.878}, {111.365, 173.022, 35.608, 39.235}, {143.132, 219.067, 41.077, 43.581}, {178.887, 275.226, 46.596, 48.010}, {218.223, 333.059, 52.006, 51.895}},
        {{6.304, 10.401, 6.304, 10.401}, {16.472, 25.598, 11.678, 16.594}, {30.537, 46.768, 17.012, 22.483}, {48.558, 73.402, 22.404, 27.830}, {70.414, 105.992, 27.806, 32.819}, {96.266, 144.655, 33.269, 37.691}, {125.921, 188.614, 38.652, 41.647}, {159.700, 237.655, 44.194, 46.020}, {197.326, 294.016, 49.701, 50.864}, {238.848, 354.799, 55.139, 53.843}}
    };

    static double gammaP(double stat, double mean, double var) {
        if (!(stat > 0)) return 1;
        return 1 - org.hipparchus.special.Gamma.regularizedGammaP(mean * mean / var, stat * mean / var);
    }

    static double gammaQ(double p, double mean, double var) { return new org.hipparchus.distribution.continuous.GammaDistribution(mean * mean / var, var / mean).inverseCumulativeProbability(p); }

    static MtsTable johansen(MtsData z, int p, String type) {
        Estim.clean(z);
        int k = z.k(), n = z.T(), cs = switch (type.toLowerCase()) { case "none", "n" -> 0; case "const", "c" -> 1; case "trend", "ct" -> 2; default -> throw new IllegalArgumentException("NJTS: the type must be \"none\", \"const\" or \"trend\"."); };
        Estim.need(p >= 1, "the VAR order p must be at least 1.");
        Estim.need(k <= 10, "the test takes at most ten series.");
        int first = Math.max(p, 1), m = n - first, kk = k + (cs > 0 ? 1 : 0), w = (cs == 1 ? 0 : 1) + k * (p - 1);
        Estim.need(m > w + kk + 5, n + " rows are too few for a VAR(" + p + ") in " + k + " series.");
        double[][] d = new double[m][k], lev = new double[m][kk], x = new double[m][w];
        for (int t = first; t < n; t++) {
            int i = t - first, h = 0;
            for (int j = 0; j < k; j++) { d[i][j] = z.x[t][j] - z.x[t - 1][j]; lev[i][j] = z.x[t - 1][j]; }
            if (cs == 1) lev[i][k] = 1;
            if (cs == 2) lev[i][k] = t + 1;
            if (cs != 1) x[i][h++] = 1;
            for (int l = 1; l < p; l++) for (int j = 0; j < k; j++) x[i][h++] = z.x[t - l][j] - z.x[t - l - 1][j];
        }
        double[][] r0 = w == 0 ? d : La.ols(x, d).res(), r1 = w == 0 ? lev : La.ols(x, lev).res();
        double[] sc = new double[kk];
        for (int j = 0; j < kk; j++) { double s = 0; for (double[] r : r1) s += r[j] * r[j]; sc[j] = Math.sqrt(s / m); Estim.need(sc[j] > 0, "a series is constant."); for (double[] r : r1) r[j] /= sc[j]; }
        double[][] s00 = La.scale(La.cross(r0, r0), 1.0 / m), s11 = La.scale(La.cross(r1, r1), 1.0 / m), s01 = La.scale(La.cross(r0, r1), 1.0 / m);
        double[][] c = La.cholOrFail(s11, "moment matrix of the lagged levels"), ci = La.lowerInv(c), g = La.mul(ci, La.t(s01));
        La.Eig e = La.symEig(La.mul(La.mul(g, La.invSpd(s00)), La.t(g)));
        double[] ev = Arrays.copyOf(e.values(), k);
        double[][] v = La.cols(La.mul(La.t(ci), e.vectors()), 0, k);        // S11-orthonormal vectors
        for (int i = 0; i < kk; i++) for (int j = 0; j < k; j++) v[i][j] /= sc[i];
        for (int j = 0; j < k; j++) { double f = v[0][j]; for (int i = 0; i < kk; i++) v[i][j] /= f; }
        double[][] vs = La.copy(v);
        for (int i = 0; i < kk; i++) for (int j = 0; j < k; j++) vs[i][j] *= sc[i];
        double[][] alpha = La.mul(s01, vs), q = La.mul(La.mul(La.t(vs), s11), vs);
        for (double[] a : alpha) for (int j = 0; j < k; j++) a[j] /= q[j][j];
        MtsTable t = new MtsTable("Johansen cointegration test").fact("series", String.join(", ", z.names)).fact("model", "VAR(" + p + ") in levels, " + m + " rows, " + new String[]{"unrestricted constant", "constant in the relations only", "trend in the relations"}[cs])
                .head("relations", "eigenvalue", "trace", "5% trace", "p, trace", "max", "5% max", "p, max");
        double tr = 0;
        double[] trace = new double[k], max = new double[k], pt = new double[k], pm = new double[k];
        for (int r = k - 1; r >= 0; r--) {
            double[] mo = MOMENTS[cs][k - r - 1];
            max[r] = -m * Math.log(1 - ev[r]); tr += max[r]; trace[r] = tr;
            pt[r] = gammaP(tr, mo[0], mo[1]); pm[r] = gammaP(max[r], mo[2], mo[3]);
        }
        int rank = 0, rm = 0;
        while (rank < k && pt[rank] < 0.05) rank++;
        while (rm < k && pm[rm] < 0.05) rm++;
        for (int r = 0; r < k; r++) { double[] mo = MOMENTS[cs][k - r - 1]; t.row(r == 0 ? "none" : "at most " + r, ev[r], trace[r], gammaQ(0.95, mo[0], mo[1]), pt[r], max[r], gammaQ(0.95, mo[2], mo[3]), pm[r]); }
        String[] cn = new String[k], rn = Arrays.copyOf(z.names, kk);
        for (int j = 0; j < k; j++) cn[j] = "w" + (j + 1);
        if (cs > 0) rn[k] = cs == 1 ? "constant" : "trend";
        t.print("Relations beta, first series set to 1 (columns, strongest first)", rn, cn, v).print("Loadings alpha", z.names, cn, alpha);
        t.put("beta", v).put("alpha", alpha).put("eigenvalues", new double[][]{ev}).put("trace", new double[][]{trace}).put("max", new double[][]{max}).put("p.trace", new double[][]{pt}).put("p.max", new double[][]{pm}).put("rank", rank);
        String s = rank == 0 ? "The trace test finds no cointegration at 5%: model the differences with a VAR." : rank == k ? "The trace test rejects every rank: the series look stationary, so a VAR in levels is enough."
                : "The trace test finds " + rank + " cointegrating relation" + (rank == 1 ? "" : "s") + " at 5%. Next: ECMvar1(z, " + p + ", beta) with the first " + (rank == 1 ? "column" : rank + " columns") + " of beta.";
        return t.read(s + (rm != rank ? " The largest-eigenvalue test finds " + rm + "." : ""));
    }
}
