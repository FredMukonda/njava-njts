package njava.njts;

/** GARCH(1,1) of one series with mean zero, normal or standardised t innovations, by maximum likelihood. */
final class Garch {
    /** omega, alpha, beta and, for the t distribution, the degrees of freedom. */
    double[] par, se;
    double[][] cov;
    /** Conditional variances, with the forecast for the next period at the end. */
    double[] h;
    /** Standardised residuals. */
    double[] z;
    double logLik;

    static Garch fit(double[] y, boolean t) {
        int n = y.length;
        Estim.need(n > 30, n + " observations are too few for a GARCH model.");
        double s2 = La.dot(y, y) / n;
        Estim.need(s2 > 0, "a series is constant.");
        double[] e = new double[n];
        for (int i = 0; i < n; i++) e[i] = y[i] / Math.sqrt(s2);
        double[] lo = t ? new double[]{1e-7, 1e-8, 1e-8, 2.05} : new double[]{1e-7, 1e-8, 1e-8}, hi = t ? new double[]{5, 1, 1, 200} : new double[]{5, 1, 1};
        Opt best = null;
        for (double[] s : new double[][]{{0.1, 0.1, 0.8}, {0.05, 0.05, 0.9}, {0.3, 0.2, 0.5}}) {
            Opt o = Opt.min(p -> -like(p, e, null), t ? new double[]{s[0], s[1], s[2], 8} : s, lo, hi);
            if (best == null || o.value < best.value - 1e-6) best = o;
        }
        Garch g = new Garch();
        g.par = best.x; g.se = best.se; g.cov = best.cov;
        g.h = new double[n + 1];
        g.logLik = like(g.par, e, g.h) - n * Math.log(s2) / 2;
        g.par[0] *= s2; g.se[0] *= s2;
        for (int i = 0; i < g.par.length; i++) { g.cov[0][i] *= s2; g.cov[i][0] *= s2; }
        g.z = new double[n];
        for (int i = 0; i <= n; i++) { g.h[i] *= s2; if (i < n) g.z[i] = y[i] / Math.sqrt(g.h[i]); }
        return g;
    }

    /** Log likelihood; the recursion starts at the variance of the series. */
    private static double like(double[] p, double[] e, double[] out) {
        int n = e.length;
        double start = 1, h = p[0] + (p[1] + p[2]) * start, l = 0, v = p.length > 3 ? p[3] : 0, c = v > 0 ? La.lgamma((v + 1) / 2) - La.lgamma(v / 2) - 0.5 * Math.log(Math.PI * (v - 2)) : -0.5 * Math.log(2 * Math.PI);
        for (int i = 0; i < n; i++) {
            if (!(h > 0) || h > 1e50) return Double.NEGATIVE_INFINITY;
            if (out != null) out[i] = h;
            double q = e[i] * e[i];
            l += c - 0.5 * Math.log(h) - (v > 0 ? (v + 1) / 2 * Math.log1p(q / (h * (v - 2))) : q / (2 * h));
            h = p[0] + p[1] * q + p[2] * h;
        }
        if (out != null) out[n] = h;
        return l;
    }
}
