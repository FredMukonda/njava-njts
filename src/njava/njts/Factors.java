package njava.njts;

import java.util.*;
import njava.Out;

/** Principal components and factor models. */
final class Factors {
    private Factors() {}

    private static String[] numbered(String s, int n) { String[] r = new String[n]; for (int i = 0; i < n; i++) r[i] = s + (i + 1); return r; }

    /** Turns the sign of each column so that its weights add up to a positive number. */
    private static void signs(double[][] v, double[][]... more) {
        for (int j = 0; j < v[0].length; j++) {
            double s = 0;
            for (double[] r : v) s += r[j];
            if (s < 0) { for (double[] r : v) r[j] = -r[j]; for (double[][] m : more) for (double[] r : m) r[j] = -r[j]; }
        }
    }

    static MtsTable pca(MtsData z, boolean cor) {
        Estim.clean(z);
        int k = z.k(), n = z.T();
        double[][] c = La.center(z.x), s = La.scale(La.cross(c, c), 1.0 / n);
        if (cor) { for (int j = 0; j < k; j++) { double d = Math.sqrt(s[j][j]); for (double[] r : c) r[j] /= d; } s = La.cov2cor(s); }
        La.Eig e = La.symEig(s);
        double[][] v = e.vectors();
        signs(v);
        double[] val = Arrays.stream(e.values()).map(x -> Math.max(x, 0)).toArray();
        double tot = Arrays.stream(val).sum(), cum = 0;
        MtsTable t = new MtsTable("Principal components").fact("matrix", cor ? "correlations" : "covariances").head("component", "std.dev.", "variance", "share", "cumulated");
        String[] cn = numbered("comp", k);
        int half = 0;
        for (int j = 0; j < Math.min(k, 30); j++) { cum += val[j] / tot; if (half == 0 && cum >= 0.8) half = j + 1; t.row(cn[j], Math.sqrt(val[j]), val[j], val[j] / tot, cum); }
        int show = Math.min(k, 8);
        if (k <= 60) t.print("Weights" + (show < k ? " of the first " + show : ""), z.names, Arrays.copyOf(cn, show), La.cols(v, 0, show));
        double[][] load = La.copy(v);
        for (double[] r : load) for (int j = 0; j < k; j++) r[j] *= Math.sqrt(val[j]);
        t.put("sdev", new double[][]{Arrays.stream(val).map(Math::sqrt).toArray()}).put("weights", v).put("loadings", load).put("scores", La.mul(c, v));
        t.chart = () -> MtsCharts.scree("Principal components", val);
        return t.read((half > 0 ? half + " of " + k + " components explain at least 80% of the variance. " : "") + "A component with almost no variance is a linear combination that hardly moves.");
    }

    static MtsTable fa(MtsData z, int m, String rotation) {
        Estim.clean(z);
        int k = z.k(), n = z.T(), df = ((k - m) * (k - m) - k - m) / 2;
        Estim.need(m >= 1 && df >= 0, m + " factors are too many for " + k + " series.");
        double[][] r = La.cor(z.x), ri = La.invSpd(r);
        double[] st = new double[k];
        for (int i = 0; i < k; i++) st[i] = Math.min(0.95, Math.max(0.02, (1 - 0.5 * m / k) / ri[i][i]));
        java.util.function.ToDoubleFunction<double[]> f = p -> { double[] e = La.symEig(scaled(r, p)).values(); double s = m - k; for (int j = m; j < k; j++) s += e[j] - Math.log(Math.max(e[j], 1e-300)); return s; };
        Opt o = Opt.min(f, st, Opt.fill(k, 0.005), Opt.fill(k, 1));
        La.Eig e = La.symEig(scaled(r, o.x));
        double[][] l = new double[k][m];
        for (int i = 0; i < k; i++) for (int j = 0; j < m; j++) l[i][j] = Math.sqrt(o.x[i]) * e.vectors()[i][j] * Math.sqrt(Math.max(0, e.values()[j] - 1));
        boolean vm = rotation.equalsIgnoreCase("varimax") && m > 1;
        if (vm) l = varimax(l);
        signs(l);
        double[] ss = new double[m];
        for (double[] a : l) for (int j = 0; j < m; j++) ss[j] += a[j] * a[j];
        String[] cn = numbered("factor", m);
        String[] hd = new String[m + 2];
        hd[0] = "series"; hd[m + 1] = "own variance";
        System.arraycopy(cn, 0, hd, 1, m);
        MtsTable t = new MtsTable("Factor model by maximum likelihood").fact("factors", m + (vm ? ", varimax rotation" : "")).head(hd);
        for (int i = 0; i < k; i++) { Object[] w = new Object[m + 2]; w[0] = z.names[i]; for (int j = 0; j < m; j++) w[j + 1] = l[i][j]; w[m + 1] = o.x[i]; t.row(w); }
        Object[] w = new Object[m + 2];
        w[0] = "share of variance"; w[m + 1] = null;
        for (int j = 0; j < m; j++) w[j + 1] = ss[j] / k;
        t.row(w);
        double stat = (n - 1 - (2 * k + 5) / 6.0 - 2 * m / 3.0) * o.value, p = df > 0 ? La.chi2p(stat, df) : Double.NaN;
        double[][] zs = La.center(z.x);
        for (int j = 0; j < k; j++) { double s = 0; for (double[] a : zs) s += a[j] * a[j]; s = Math.sqrt(s / (n - 1)); for (double[] a : zs) a[j] /= s; }
        t.put("loadings", l).put("uniquenesses", new double[][]{o.x}).put("scores", La.mul(zs, La.mul(ri, l))).put("statistic", stat).put("df", df).put("p-value", p);
        MtsData sc = new MtsData(t.get("scores"), cn, z.time);
        t.chart = () -> MtsCharts.series("Factor scores", sc);
        return t.read("Test that " + m + " factors are enough: chi2(" + df + ") = " + Out.f(stat, 2) + ", p-value " + Out.f(p, 4) + (p < 0.05 ? ". More factors may be needed." : ". They are enough at 5%."));
    }

    private static double[][] scaled(double[][] r, double[] p) { double[][] s = new double[r.length][r.length]; for (int i = 0; i < r.length; i++) for (int j = 0; j < r.length; j++) s[i][j] = r[i][j] / Math.sqrt(p[i] * p[j]); return s; }

    static double[][] varimax(double[][] l0) {
        double[][] l = La.copy(l0);
        int k = l.length, m = l[0].length;
        double[] h = new double[k];
        for (int i = 0; i < k; i++) { h[i] = Math.sqrt(La.dot(l[i], l[i])); for (int j = 0; j < m; j++) l[i][j] /= h[i]; }
        for (int it = 0; it < 500; it++) {
            double big = 0;
            for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) {
                double A = 0, B = 0, C = 0, D = 0;
                for (double[] r : l) { double u = r[a] * r[a] - r[b] * r[b], v = 2 * r[a] * r[b]; A += u; B += v; C += u * u - v * v; D += 2 * u * v; }
                double g = Math.atan2(D - 2 * A * B / k, C - (A * A - B * B) / k) / 4, c = Math.cos(g), s = Math.sin(g);
                big = Math.max(big, Math.abs(g));
                for (double[] r : l) { double x = r[a], y = r[b]; r[a] = c * x + s * y; r[b] = -s * x + c * y; }
            }
            if (big < 1e-10) break;
        }
        for (int i = 0; i < k; i++) for (int j = 0; j < m; j++) l[i][j] *= h[i];
        return l;
    }

    /** Factors of a panel with more series than periods: principal components of the T x T matrix. */
    static MtsTable apca(MtsData z, int m) {
        Estim.clean(z);
        int n = z.T(), k = z.k();
        Estim.need(k > n, "this method is for more series than periods; here there are " + k + " series and " + n + " periods. Use PCA(z).");
        Estim.need(m >= 1 && m < n, "the number of factors must lie between 1 and " + (n - 1) + ".");
        double[][] y = La.center(La.t(z.x));
        La.Eig e = La.symEig(La.scale(La.cross(y, y), 1.0 / k));
        double[][] f = La.cols(e.vectors(), 0, m), l = La.mul(y, f);
        signs(f, l);
        double[] val = Arrays.stream(e.values()).map(x -> Math.max(x, 0)).toArray();
        double tot = Arrays.stream(val).sum(), cum = 0;
        MtsTable t = new MtsTable("Asymptotic principal components").fact("panel", k + " series, " + n + " periods").head("factor", "std.dev.", "share", "cumulated");
        for (int j = 0; j < Math.min(n, 15); j++) { cum += val[j] / tot; t.row(j + 1, Math.sqrt(val[j]), val[j] / tot, cum); }
        String[] rn = new String[n], cn = numbered("factor", m);
        for (int i = 0; i < n; i++) rn[i] = MtsData.tm(z.time[i]);
        t.print("Factors", rn, cn, f);
        StringBuilder s = new StringBuilder();
        for (int j = 0; j < m; j++) { int b = 0; for (int i = 1; i < k; i++) if (Math.abs(l[i][j]) > Math.abs(l[b][j])) b = i; s.append(j > 0 ? ", " : "").append(z.names[b]).append(" on factor ").append(j + 1); }
        t.put("factors", f).put("loadings", l).put("sdev", new double[][]{Arrays.stream(val).map(Math::sqrt).toArray()});
        t.chart = () -> MtsCharts.scree("Asymptotic principal components", val);
        return t.read("Largest loadings: " + s + ".");
    }

    /** Factor model whose loadings are H times a small matrix, so that they follow known groups. */
    static MtsTable constrained(MtsData z, double[][] h, int r) {
        Estim.clean(z);
        int n = z.T(), k = z.k(), m = h[0].length;
        Estim.need(h.length == k, "H must have one row per series (" + k + ").");
        Estim.need(r >= 1 && r <= m, "the number of factors must lie between 1 and " + m + ".");
        double[][] x = La.center(z.x);
        for (int j = 0; j < k; j++) { double s = 0; for (double[] a : x) s += a[j] * a[j]; s = Math.sqrt(s / (n - 1)); for (double[] a : x) a[j] /= s; }
        double[][] v1 = La.cov(x), y = La.mul(x, h), hi = La.symPow(La.cross(h, h), -0.5), yh = La.mul(y, hi);
        La.Eig free = La.symEig(v1), e = La.symEig(La.scale(La.cross(yh, yh), 1.0 / n));
        double[][] f = La.mul(yh, La.cols(e.vectors(), 0, r));
        for (int j = 0; j < r; j++) { double s = njava.Stats.sd(La.col(f, j)); for (double[] a : f) a[j] /= s; }
        double[][] om = La.scale(La.mul(La.mul(hi, hi), La.cross(y, f)), 1.0 / n);
        signs(om, f);
        double[][] ho = La.mul(h, om), psi = La.sub(v1, La.mul(ho, La.t(ho)));
        double share = La.trace(La.cross(ho, ho)) / k, un = 0;
        for (int j = 0; j < r; j++) un += free.values()[j] / k;
        String[] cn = numbered("factor", r), hn = numbered("group", m);
        String[] hd = new String[r + 2];
        hd[0] = "series"; hd[r + 1] = "own variance";
        System.arraycopy(cn, 0, hd, 1, r);
        MtsTable t = new MtsTable("Constrained factor model").fact("series", k + ", standardised; " + r + " factors, " + m + " constraints").head(hd);
        for (int i = 0; i < k; i++) { Object[] w = new Object[r + 2]; w[0] = z.names[i]; for (int j = 0; j < r; j++) w[j + 1] = ho[i][j]; w[r + 1] = psi[i][i]; t.row(w); }
        t.print("Omega (loadings of the groups)", hn, cn, om).put("Omega", om).put("F", f).put("Psi", psi).put("loadings", ho).put("share", share).put("share.free", un);
        MtsData sc = new MtsData(f, cn, z.time);
        t.chart = () -> MtsCharts.series("Factors", sc);
        return t.read("The constrained factors explain " + Out.f(100 * share, 1) + "% of the variance, against " + Out.f(100 * un, 1) + "% for " + r + " free factors" + (un - share < 0.05 ? ": the constraints cost little." : "."));
    }

    /** Diffusion index forecasts of y with m principal components of x. */
    static MtsTable diffusion(double[] y, MtsData x, int orig, int m) {
        Estim.clean(x);
        int n = x.T(), k = x.k();
        Estim.need(y.length == n, "y has " + y.length + " values and x has " + n + " rows; they must match.");
        Estim.need(orig > m + 2 && orig < n, "the forecast origin must lie between " + (m + 3) + " and " + (n - 1) + ".");
        Estim.need(m >= 1 && m <= Math.min(k, orig - 1), "the number of components must lie between 1 and " + Math.min(k, orig - 1) + ".");
        double[][] in = La.rows(x.x, 0, orig), a = new double[n][k];
        double[] mu = La.means(in);
        double[][] c0 = La.cov(in);
        for (int j = 0; j < k; j++) for (int t = 0; t < n; t++) a[t][j] = (x.x[t][j] - mu[j]) / Math.sqrt(c0[j][j]);
        double[][] v = La.cols(La.symEig(La.cov(La.rows(a, 0, orig))).vectors(), 0, m);
        signs(v);
        double[][] d = La.mul(a, v), reg = La.cbind(Estim.ones(n), d), yy = ArimaFit.col(y);
        La.Ls o = La.ols(La.rows(reg, 0, orig), La.rows(yy, 0, orig));
        double[] fit = La.col(La.mul(reg, o.b()), 0);
        double mse = 0, base = 0, my = njava.Stats.mean(Arrays.copyOf(y, orig));
        MtsTable t = new MtsTable("Diffusion index forecasts").fact("model", "y on " + m + " principal components of " + k + " series").fact("sample", "rows 1 to " + orig + "; forecasts for rows " + (orig + 1) + " to " + n).head("measure", "value");
        double[][] out = new double[n - orig][];
        for (int i = orig; i < n; i++) { double e = y[i] - fit[i]; mse += e * e / (n - orig); base += (y[i] - my) * (y[i] - my) / (n - orig); out[i - orig] = new double[]{y[i], fit[i]}; }
        t.row("mean squared error", Out.f(mse, 6)).row("root mean squared error", Out.f(Math.sqrt(mse), 6)).row("mean squared error of the mean", Out.f(base, 6));
        t.put("coef", o.b()).put("yhat", out).put("loadings", v).put("DFindex", d).put("MSE", mse).decimals(6);
        double[] tm = Arrays.copyOfRange(x.time, orig, n);
        t.chart = () -> MtsCharts.lines("Diffusion index forecasts", "", tm, new String[]{"actual", "forecast"}, La.t(out));
        return t.read("The components " + (mse < base ? "reduce the mean squared error by " + Out.f(100 * (1 - mse / base), 1) + "%" : "do not improve on the mean") + ". Try several values of m: too many components fit noise.");
    }
}
