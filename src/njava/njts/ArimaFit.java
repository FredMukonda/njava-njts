package njava.njts;

import java.util.*;
import njava.Out;

/**
 * A model for one series: seasonal ARIMA with explanatory series, or a transfer function model. Estimated by exact maximum
 * likelihood when the effect of the explanatory series is a finite set of lags, otherwise by conditional likelihood.
 * MA signs are those of the textbooks: (1 - theta B) a(t).
 */
public final class ArimaFit {
    public final String title;
    public String[] terms;
    public double[] coef, se;
    public double[][] cov;
    public double sigma2, logLik, aic, bic;
    /** Residuals, and the noise series that is left when the effect of the explanatory series is removed. */
    public double[] residuals, noise;
    double[] ar = {}, ma = {}, sar = {}, sma = {}, y;
    double mean;
    int[] order, sorder;
    int s, npar;
    boolean hasMean;
    java.util.function.BiFunction<Integer, double[][], double[]> path;

    ArimaFit(String title) { this.title = title; }

    /** Coefficients of the polynomial product (1 - sum a B^i)(1 - sum b B^(s j)), as weights on lags 1.. . */
    static double[] expand(double[] a, double[] b, int s) {
        double[] r = new double[a.length + s * b.length];
        for (int i = 0; i < a.length; i++) r[i] += a[i];
        for (int j = 0; j < b.length; j++) { r[(j + 1) * s - 1] += b[j]; for (int i = 0; i < a.length; i++) r[(j + 1) * s + i] -= a[i] * b[j]; }
        return r;
    }

    private static double[][][] mats(double[] a) { double[][][] m = new double[a.length][1][1]; for (int i = 0; i < a.length; i++) m[i][0][0] = a[i]; return m; }

    static double[] difference(double[] x, int d, int sd, int s) {
        double[] v = x;
        for (int i = 0; i < d; i++) { double[] w = new double[v.length - 1]; for (int t = 0; t < w.length; t++) w[t] = v[t + 1] - v[t]; v = w; }
        for (int i = 0; i < sd; i++) { double[] w = new double[v.length - s]; for (int t = 0; t < w.length; t++) w[t] = v[t + s] - v[t]; v = w; }
        return v;
    }

    /** Exact maximum likelihood; x holds explanatory series in columns, already lined up with y, or is null. */
    static ArimaFit fit(String name, double[] y0, int[] order, int[] sorder, int s, double[][] x0, String[] xn, boolean mean, boolean errors) {
        int p = order[0], q = order[2], P = sorder[0], Q = sorder[2], nx = x0 == null ? 0 : x0[0].length;
        double[] y = difference(y0, order[1], sorder[1], s);
        double[][] x = new double[y.length][nx];
        for (int j = 0; j < nx; j++) { double[] c = difference(La.col(x0, j), order[1], sorder[1], s); for (int t = 0; t < y.length; t++) x[t][j] = c[t]; }
        boolean mu = mean && order[1] + sorder[1] == 0;
        int nb = nx + (mu ? 1 : 0), na = p + q + P + Q, n = y.length;
        Estim.need(n > nb + na + 2, n + " observations are too few for this model.");
        double[][] reg = mu ? La.cbind(Estim.ones(n), x) : x;
        double[] b = new double[nb], e = y.clone();
        double sy = Math.sqrt(njava.Stats.var(y));
        if (nb > 0) { double[][] yy = new double[n][1]; for (int t = 0; t < n; t++) yy[t][0] = y[t]; La.Ls o = La.ols(reg, yy); b = La.col(o.b(), 0); e = La.col(o.res(), 0); }
        java.util.function.Function<double[], double[][]> parts = v -> new double[][]{Arrays.copyOfRange(v, 0, p), Arrays.copyOfRange(v, p, p + q), Arrays.copyOfRange(v, p + q, p + q + P), Arrays.copyOfRange(v, p + q + P, na), Arrays.copyOfRange(v, na, na + nb)};
        double[] st = new double[na + nb];
        System.arraycopy(b, 0, st, na, nb);
        int lag = Math.max(p + s * P, q + s * Q);
        if (na > 0) {
            double[] c0 = new double[na];
            Arrays.fill(c0, 0.05);
            double[] e0 = e;
            int first = Math.min(p + s * P, n / 2);
            Gls.Resid r = v -> { double[][] c = parts.apply(Arrays.copyOf(v, na + nb)); return css(e0, expand(c[0], c[2], s), expand(c[1], c[3], s), first); };
            try {
                double[] c = Gls.fit(r, c0, false).par;
                double[][] pt = parts.apply(Arrays.copyOf(c, na + nb));
                for (int i = 0; i < 40 && (Space.spectral(mats(expand(pt[0], pt[2], s))) > 0.98 || Space.spectral(mats(expand(pt[1], pt[3], s))) > 0.98); i++) { for (int j = 0; j < na; j++) c[j] *= 0.95; pt = parts.apply(Arrays.copyOf(c, na + nb)); }
                System.arraycopy(c, 0, st, 0, na);
            } catch (IllegalArgumentException ignored) {}
        }
        double[][] one = {{1}};
        java.util.function.Function<double[], double[]> clean = v -> { double[] u = y.clone(); for (int t = 0; t < n; t++) for (int j = 0; j < nb; j++) u[t] -= v[na + j] * reg[t][j]; return u; };
        java.util.function.ToDoubleFunction<double[]> f = v -> {
            double[][] c = parts.apply(v);
            double[] u = clean.apply(v), am = expand(c[1], c[3], s);
            if (am.length > 0 && Space.spectral(mats(am)) > 1.0000001) return Double.POSITIVE_INFINITY;
            double[][] z = new double[n][1], in = new double[n][];
            for (int t = 0; t < n; t++) z[t][0] = u[t];
            double l1 = Space.logLik(z, mats(expand(c[0], c[2], s)), mats(am), one, in, true);
            if (Double.isInfinite(l1)) return Double.POSITIVE_INFINITY;
            double ss = 0;
            for (double[] a : in) ss += a[0] * a[0];
            return -(l1 + ss / 2 - n / 2.0 - n / 2.0 * Math.log(ss / n));      // sigma2 concentrated out
        };
        double[] par = st, sd = new double[na + nb];
        double[][] cv = new double[na + nb][na + nb];
        double val;
        if (na + nb > 0) { Opt o = Opt.min(f, st, Opt.fill(na + nb, Double.NEGATIVE_INFINITY), Opt.fill(na + nb, Double.POSITIVE_INFINITY)); par = o.x; sd = o.se; cv = o.cov; val = o.value; }
        else val = f.applyAsDouble(par);
        ArimaFit r = new ArimaFit(label(name, order, sorder, s));
        double[][] c = parts.apply(par), z = new double[n][1], in = new double[n][];
        r.ar = c[0]; r.ma = c[1]; r.sar = c[2]; r.sma = c[3];
        r.coef = par; r.se = sd; r.cov = cv; r.logLik = -val; r.order = order; r.sorder = sorder; r.s = s; r.y = y0; r.hasMean = mu;
        r.noise = clean.apply(par);
        for (int t = 0; t < n; t++) z[t][0] = r.noise[t];
        Space.logLik(z, mats(expand(c[0], c[2], s)), mats(expand(c[1], c[3], s)), one, in, true);
        r.residuals = La.col(in, 0);
        r.sigma2 = La.dot(r.residuals, r.residuals) / n;
        List<String> t = armaTerms(p, q, P, Q, s);
        if (mu) { t.add("mean"); r.mean = c[4][0]; }
        for (int j = 0; j < nx; j++) t.add(xn[j]);
        r.terms = t.toArray(new String[0]);
        r.criteria(n);
        return r;
    }

    static List<String> armaTerms(int p, int q, int P, int Q, int s) {
        List<String> t = new ArrayList<>();
        for (int i = 1; i <= p; i++) t.add("ar" + i);
        for (int i = 1; i <= q; i++) t.add("ma" + i);
        for (int i = 1; i <= P; i++) t.add("sar" + i * s);
        for (int i = 1; i <= Q; i++) t.add("sma" + i * s);
        return t;
    }

    static String label(String name, int[] o, int[] so, int s) {
        return "ARIMA(" + o[0] + "," + o[1] + "," + o[2] + ")" + (so[0] + so[1] + so[2] > 0 ? "(" + so[0] + "," + so[1] + "," + so[2] + ")[" + s + "]" : "") + " model of " + name;
    }

    void criteria(int n) { npar = coef.length + 1; aic = -2 * logLik + 2 * npar; bic = -2 * logLik + Math.log(n) * npar; }

    /** Conditional residuals of an ARMA filter from row first on. */
    static double[][] css(double[] u, double[] a, double[] m, int first) {
        double[] e = new double[u.length];
        double[][] r = new double[u.length - first][1];
        for (int t = first; t < u.length; t++) {
            double v = u[t];
            for (int i = 0; i < a.length && i < t; i++) v -= a[i] * u[t - i - 1];
            for (int i = 0; i < m.length && t - i - 1 >= first; i++) v += m[i] * e[t - i - 1];
            if (!(Math.abs(v) < 1e60)) return null;
            e[t] = v;
            r[t - first][0] = v;
        }
        return r;
    }

    /** Forecasts of the next h values (models without explanatory series): {forecasts, standard errors}. */
    public double[][] predict(int h) {
        Estim.need(order != null && terms.length == ar.length + ma.length + sar.length + sma.length + (hasMean ? 1 : 0), "predict(h) is for models without explanatory series.");
        return predict(y, h);
    }

    /** Forecasts with these coefficients from the end of another stretch of the series. */
    double[][] predict(double[] x, int h) {
        double[] a = expand(ar, sar, s), m = expand(ma, sma, s), u = difference(x, order[1], sorder[1], s).clone();
        int n = u.length;
        for (int t = 0; t < n; t++) u[t] -= mean;
        double[][] z = new double[n][1], in = new double[n][];
        for (int t = 0; t < n; t++) z[t][0] = u[t];
        Space.logLik(z, mats(a), mats(m), new double[][]{{1}}, in, false);
        double[] full = a;                                          // AR weights for the undifferenced series
        for (int i = 0; i < order[1]; i++) full = times(full, 1);
        for (int i = 0; i < sorder[1]; i++) full = times(full, s);
        double[] v = Arrays.copyOf(x, x.length + h);
        if (order[1] + sorder[1] == 0) for (int t = 0; t < x.length; t++) v[t] -= mean;
        double[][] r = new double[2][h];
        double[] psi = new double[h];
        double s2 = 0;
        for (int i = 0; i < h; i++) {
            double f = 0;
            for (int l = 0; l < full.length; l++) f += full[l] * v[x.length + i - l - 1];
            for (int l = i; l < m.length; l++) if (n + i - l - 1 >= 0) f -= m[l] * in[n + i - l - 1][0];
            v[x.length + i] = f;
            r[0][i] = f + (order[1] + sorder[1] == 0 ? mean : 0);
            psi[i] = i == 0 ? 1 : i <= m.length ? -m[i - 1] : 0;
            for (int l = 0; l < Math.min(i, full.length); l++) psi[i] += full[l] * psi[i - l - 1];
            s2 += psi[i] * psi[i] * sigma2;
            r[1][i] = Math.sqrt(s2);
        }
        return r;
    }

    private static double[] times(double[] a, int s) {
        double[] r = new double[a.length + s];
        for (int i = 0; i < a.length; i++) { r[i] += a[i]; r[i + s] -= a[i]; }
        r[s - 1] += 1;
        return r;
    }

    String text() {
        MtsTable t = new MtsTable(title).fact("log-likelihood", Out.f(logLik, 3)).fact("sigma^2", String.format(Locale.US, "%.5g", sigma2)).fact("AIC, BIC", Out.f(aic, 3) + ",  " + Out.f(bic, 3)).head("term", "estimate", "std.dev.", "t", "p");
        for (int i = 0; i < coef.length; i++) t.row(terms[i], coef[i], se[i], coef[i] / se[i], La.normp(coef[i] / se[i]));
        double[] q = Checks.ljung(col(residuals), Math.min(12, residuals.length / 4));
        int df = Math.max(1, q.length - ar.length - ma.length - sar.length - sma.length);
        double p = La.chi2p(q[q.length - 1], df);
        return t.read("Ljung-Box Q(" + q.length + ") of the residuals: " + Out.f(q[q.length - 1], 2) + ", p-value " + Out.f(p, 3) + (p < 0.05 ? ". Some serial correlation is left." : ". No serial correlation is left at 5%.")).text();
    }

    static double[][] col(double[] v) { double[][] r = new double[v.length][1]; for (int i = 0; i < v.length; i++) r[i][0] = v[i]; return r; }

    /** Prints the estimates. */
    public ArimaFit summary() { System.out.println(text()); return this; }

    @Override public String toString() { return title + ", sigma^2 " + String.format(Locale.US, "%.4g", sigma2) + " (type .summary() for details)"; }
}
