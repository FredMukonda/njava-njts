package njava.njts;

import java.util.*;
import njava.Out;

/** Order selection, cross-correlations, Ljung-Box and ARCH tests, Granger causality, decompositions, theoretical moments. */
final class Checks {
    private Checks() {}

    // ------------------------------------------------------------------ cross-correlations

    /** Cross-correlation matrices 0..lags; entry [l][i][j] is the correlation of series i at t with series j at t - l. */
    static double[][][] ccf(double[][] x, int lags) {
        int n = x.length, k = x[0].length;
        double[][] c = La.center(x);
        double[] sd = La.diagOf(La.cov(x));
        double[][][] r = new double[lags + 1][k][k];
        for (int l = 0; l <= lags; l++) for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) {
            double s = 0;
            for (int t = l; t < n; t++) s += c[t][i] * c[t - l][j];
            r[l][i][j] = s / (l == 0 ? n - 1 : n) / Math.sqrt(sd[i] * sd[j]);
        }
        return r;
    }

    static MtsTable ccm(MtsData z, int lags) {
        Estim.clean(z);
        int n = z.T(), k = z.k();
        lags = Math.max(1, Math.min(lags, n - 2));
        double[][][] r = ccf(z.x, lags);
        double[][] ri = La.invSpd(r[0]);
        double crit = 2 / Math.sqrt(n);
        MtsTable t = new MtsTable("Cross-correlation matrices").fact("series", String.join(", ", z.names)).fact("rows", n + ";  + and - mark correlations beyond 2/sqrt(T) = " + Out.f(crit, 3));
        t.head("lag", "test", "df", "p-value", "largest");
        StringBuilder pic = new StringBuilder();
        double[] pv = new double[lags];
        for (int l = 1; l <= lags; l++) {
            double q = La.trace(La.mul(La.mul(La.t(r[l]), ri), La.mul(r[l], ri))) * n * (double) n / (n - l);
            pv[l - 1] = La.chi2p(q, k * k);
            double big = 0;
            for (double[] a : r[l]) for (double v : a) if (Math.abs(v) > Math.abs(big)) big = v;
            t.row(l, q, k * k, pv[l - 1], big);
        }
        if (k <= 12) {
            int per = Math.max(1, Math.min(12, (Math.min(100, Out.width) - 14) / Math.max(2 * k + 2, 7)));
            for (int a = 1; a <= lags; a += per) {
                StringBuilder h = new StringBuilder(Out.pad("", 12, false));
                for (int l = a; l < Math.min(lags + 1, a + per); l++) h.append(Out.pad("lag " + l, Math.max(2 * k + 2, 7), false));
                pic.append(h.toString().stripTrailing()).append('\n');
                for (int i = 0; i < k; i++) {
                    StringBuilder b = new StringBuilder(Out.pad(njava.Stats.shorten(z.names[i], 10), 12, false));
                    for (int l = a; l < Math.min(lags + 1, a + per); l++) { StringBuilder c = new StringBuilder(); for (int j = 0; j < k; j++) c.append(r[l][i][j] > crit ? "+ " : r[l][i][j] < -crit ? "- " : ". "); b.append(Out.pad(c.toString(), Math.max(2 * k + 2, 7), false)); }
                    pic.append(b.toString().stripTrailing()).append('\n');
                }
                pic.append('\n');
            }
            t.print("Signs (rows: series at t, columns: series at t - lag)", pic.toString().stripTrailing());
        }
        double[][] all = new double[k * k][lags + 1], pm = new double[1][];
        for (int l = 0; l <= lags; l++) for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) all[j * k + i][l] = r[l][i][j];
        pm[0] = pv;
        t.put("ccm", all).put("pvalue", pm).print("Correlations in the same period (lag 0)", z.names, z.names, r[0]);
        int sig = 0;
        for (double v : pv) if (v < 0.05) sig++;
        t.read(sig == 0 ? "No lag is significant at 5%: the series show no linear dependence over time." : sig + " of " + lags + " lags are significant at 5%.");
        t.chart = () -> MtsCharts.ccm("Cross-correlations", z.names, r, n, pv);
        return t;
    }

    /** Q(m) statistics for m = 1..lags. */
    static double[] ljung(double[][] x, int lags) {
        int n = x.length;
        double[][] gi = La.invSpd(La.cov(x));
        double[] q = new double[lags];
        double s = 0;
        for (int l = 1; l <= lags; l++) {
            double[][] g = autocov(x, l);
            s += (double) n * n * La.trace(La.mul(La.mul(La.t(g), gi), La.mul(g, gi))) / (n - l);
            q[l - 1] = s;
        }
        return q;
    }

    /** Covariance of x(t) and x(t-l) as MTS computes it: each part centred at its own mean, divisor n - 1. */
    private static double[][] autocov(double[][] x, int l) {
        int n = x.length;
        return La.scale(La.cross(La.center(La.rows(x, l, n)), La.center(La.rows(x, 0, n - l))), 1.0 / (n - 1));
    }

    static MtsTable mq(MtsData z, int lags, int adj) {
        Estim.clean(z);
        int k = z.k();
        lags = Math.max(1, Math.min(lags, z.T() - 2));
        double[] q = ljung(z.x, lags), pv = new double[lags];
        MtsTable t = new MtsTable("Ljung-Box statistics").fact("series", String.join(", ", z.names)).fact("null", "no cross-correlations at lags 1 to m" + (adj > 0 ? "; degrees of freedom less " + adj : "")).head("m", "Q(m)", "df", "p-value");
        String first = null;
        for (int l = 1; l <= lags; l++) {
            int df = l * k * k - adj;
            pv[l - 1] = df >= k * k ? La.chi2p(q[l - 1], df) : Double.NaN;
            if (first == null && pv[l - 1] < 0.05) first = "m = " + l;
            t.row(l, q[l - 1], df > 0 ? (Object) df : "", pv[l - 1]);
        }
        t.put("pvalue", new double[][]{pv}).put("Q", new double[][]{q});
        t.read(first == null ? "All p-values are above 5%: no sign of remaining linear dependence." : "Dependence is significant at 5% from " + first + ".");
        t.chart = () -> MtsCharts.pvalues("Ljung-Box statistics", pv);
        return t;
    }

    static MtsTable diagnose(MtsModel m, int lags, int adj) {
        MtsData e = m.residualData();
        lags = Math.min(lags, e.T() / 4);
        MtsTable c = ccm(e, lags), q = mq(e, lags, adj);
        MtsTable t = new MtsTable("Checks of the " + m.title);
        double[] pv = q.get("pvalue")[0], cp = c.get("pvalue")[0], qs = q.get("Q")[0];
        t.fact("residuals", e.T() + " rows of " + String.join(", ", e.names)).head("lag", "p, this lag", "Q(1 to lag)", "df", "p, Q");
        int bad = 0, done = 0;
        for (int l = 0; l < lags; l++) { int df = (l + 1) * e.k() * e.k() - adj; t.row(l + 1, cp[l], qs[l], df > 0 ? (Object) df : "", pv[l]); if (!Double.isNaN(pv[l])) { done++; if (pv[l] < 0.05) bad++; } }
        t.put("pvalue", q.get("pvalue")).put("ccm", c.get("ccm"));
        t.read(done == 0 ? "The model has more coefficients than these lags have correlations: check more lags."
                : bad == 0 ? "The residuals show no serial or cross correlation at 5%: the model describes the linear dependence well."
                : bad < done / 4.0 ? "Most Q statistics are insignificant; a few p-values are below 5%." : "Many Q statistics are significant: the model leaves dependence in the residuals. Try more lags or MA terms.");
        t.chart = () -> MtsCharts.checks("Residuals of the " + m.title, e, ccf(e.x, Math.min(12, e.T() / 4)), cp, pv);
        return t;
    }

    // ------------------------------------------------------------------ order selection

    static MtsTable varOrder(MtsData z, int maxp, boolean common) {
        Estim.clean(z);
        Estim.need(maxp >= 1, "the largest order must be at least 1.");
        Estim.need(z.T() - maxp > z.k() * maxp + 1, z.T() + " rows are too few for " + maxp + " lags of " + z.k() + " series.");
        double[][] r = Estim.orders(z.x, maxp, common);
        int a = Estim.best(r, 1), b = Estim.best(r, 2), h = Estim.best(r, 3), last = 0;
        MtsTable t = new MtsTable("VAR order selection").fact("series", String.join(", ", z.names)).fact("sample", common ? "the same rows for every order" : "all rows that each order allows");
        t.fact("chosen", "AIC " + a + ",  BIC " + b + ",  HQ " + h).head("p", "AIC", "BIC", "HQ", "M(p)", "p-value");
        for (int p = 0; p <= maxp; p++) {
            t.row(p, mark(r[p][1], p == a), mark(r[p][2], p == b), mark(r[p][3], p == h), p == 0 ? (Object) "" : r[p][4], p == 0 ? (Object) "" : r[p][5]);
            if (p > 0 && r[p][5] < 0.05) last = p;
        }
        t.put("aicor", a).put("bicor", b).put("hqor", h).put("criteria", r);
        t.read("* marks the lowest value. M(p) tests lag p against p - 1; the last one significant at 5% is " + last + ".");
        return t;
    }

    private static Object mark(double v, boolean best) { return new MtsTable.Mark(v, Out.f(v, 4) + (best ? "*" : " ")); }

    static MtsTable varxOrder(MtsData z, MtsData x, int maxp, int maxm) {
        Estim.clean(z);
        Estim.need(z.T() == x.T(), "z and x must have the same number of rows.");
        int k = z.k(), kx = x.k(), n = z.T();
        double[][] a = new double[maxp + 1][maxm + 1], b = new double[maxp + 1][maxm + 1], h = new double[maxp + 1][maxm + 1];
        for (int p = 0; p <= maxp; p++) for (int m = 0; m <= maxm; m++) {
            int first = Math.max(p, m), ne = n - first;
            double[][] e = new double[ne][kx * (m + 1)];
            for (int t = first; t < n; t++) for (int l = 0; l <= m; l++) System.arraycopy(x.x[t - l], 0, e[t - first], l * kx, kx);
            double[][] r = La.ols(La.cbind(Estim.lagged(z.x, p, true, first), e), La.rows(z.x, first, n)).res();
            double d = La.logdet(La.scale(La.cross(r, r), 1.0 / ne)), np = p * k * k + k * kx * (m + 1);
            a[p][m] = d + 2 * np / ne; b[p][m] = d + Math.log(ne) * np / ne; h[p][m] = d + 2 * Math.log(Math.log(ne)) * np / ne;
        }
        String[] rn = new String[maxp + 1], cn = new String[maxm + 1];
        for (int i = 0; i <= maxp; i++) rn[i] = "p = " + i;
        for (int i = 0; i <= maxm; i++) cn[i] = "m = " + i;
        int[] ia = argmin(a), ib = argmin(b), ih = argmin(h);
        return new MtsTable("VARX order selection").fact("chosen (p, m)", "AIC (" + ia[0] + ", " + ia[1] + "),  BIC (" + ib[0] + ", " + ib[1] + "),  HQ (" + ih[0] + ", " + ih[1] + ")")
                .print("AIC", rn, cn, a).print("BIC", rn, cn, b).print("HQ", rn, cn, h).put("aic", a).put("bic", b).put("hq", h)
                .put("p", ib[0]).put("m", ib[1]).read("p counts lags of the series, m lags of the explanatory series; m = 0 is their value in the same period.");
    }

    private static int[] argmin(double[][] a) { int[] b = {0, 0}; for (int i = 0; i < a.length; i++) for (int j = 0; j < a[0].length; j++) if (a[i][j] < a[b[0]][b[1]]) b = new int[]{i, j}; return b; }

    static MtsTable vmaOrder(MtsData z, int lags) {
        Estim.clean(z);
        double[] q = ljung(z.x, lags), pv = new double[lags];
        int k = z.k(), last = 0;
        MtsTable t = new MtsTable("VMA order selection").fact("null", "no cross-correlations at lags j to " + lags).head("j", "Q(j," + lags + ")", "df", "p-value");
        for (int j = 1; j <= lags; j++) {
            double s = q[lags - 1] - (j == 1 ? 0 : q[j - 2]);
            int df = k * k * (lags - j + 1);
            pv[j - 1] = La.chi2p(s, df);
            t.row(j, s, df, pv[j - 1]);
        }
        while (last < lags && pv[last] < 0.05) last++;
        t.put("pvalue", new double[][]{pv}).put("q", last).read(last == 0 ? "No dependence at 5%: the series need no VMA model." : last == lags ? "Dependence goes beyond lag " + lags + ": a VAR or VARMA model fits better than a VMA." : "The p-values stay below 5% up to j = " + last + ", which suggests a VMA(" + last + ").");
        t.chart = () -> MtsCharts.pvalues("VMA order: p-values of Q(j,m)", pv);
        return t;
    }

    // ------------------------------------------------------------------ hypotheses on a VAR

    static MtsTable granger(MtsData z, int p, String[] causes, boolean constant) {
        MtsModel m = Estim.var(z, p, constant, null);
        Set<Integer> in = new TreeSet<>();
        for (String c : causes) { int i = Arrays.asList(z.names).indexOf(c); Estim.need(i >= 0, "there is no series called " + c + "."); in.add(i); }
        int k = z.k(), d = m.coef.length, c0 = constant ? 1 : 0;
        Estim.need(!in.isEmpty() && in.size() < k, "name some of the series, not all.");
        double[][] x = Estim.lagged(z.x, p, constant, p), xi = La.invSpd(La.cross(x, x)), s = La.scale(La.cross(m.residuals, m.residuals), 1.0 / (x.length - d));
        List<String> a = new ArrayList<>(), b = new ArrayList<>();
        for (int i = 0; i < k; i++) (in.contains(i) ? a : b).add(z.names[i]);
        MtsTable t = new MtsTable("Granger causality in a VAR(" + p + ")").head("null hypothesis", "Wald", "df", "p-value");
        double[] pv = new double[2];
        for (int dir = 0; dir < 2; dir++) {
            List<int[]> r = new ArrayList<>();
            for (int e = 0; e < k; e++) if (in.contains(e) == (dir == 1)) for (int l = 0; l < p; l++) for (int j = 0; j < k; j++) if (in.contains(j) == (dir == 0)) r.add(new int[]{c0 + l * k + j, e});
            double w = wald(r, m.coef, s, xi);
            pv[dir] = La.chi2p(w, r.size());
            t.row(dir == 0 ? String.join(", ", a) + " do not cause " + String.join(", ", b) : String.join(", ", b) + " do not cause " + String.join(", ", a), w, r.size(), pv[dir]);
        }
        return t.put("pvalue", new double[][]{pv}).read(say(a, b, pv[0]) + "\n" + say(b, a, pv[1]));
    }

    private static String say(List<String> a, List<String> b, double p) { return "Past values of " + String.join(", ", a) + (p < 0.05 ? " help to predict " : " do not significantly help to predict ") + String.join(", ", b) + " (5%)."; }

    private static double wald(List<int[]> r, double[][] b, double[][] s, double[][] xi) {
        int n = r.size();
        double[][] v = new double[n][n];
        double[] w = new double[n];
        for (int i = 0; i < n; i++) { w[i] = b[r.get(i)[0]][r.get(i)[1]]; for (int j = 0; j < n; j++) v[i][j] = s[r.get(i)[1]][r.get(j)[1]] * xi[r.get(i)[0]][r.get(j)[0]]; }
        return La.dot(w, La.mul(La.invSpd(v), w));
    }

    /** Joint test that all coefficients with |t| below thres are zero. */
    static MtsTable varChi(MtsData z, int p, boolean constant, double thres) {
        MtsModel m = Estim.var(z, p, constant, null);
        double[][] x = Estim.lagged(z.x, p, constant, p), xi = La.invSpd(La.cross(x, x)), s = La.scale(La.cross(m.residuals, m.residuals), 1.0 / (x.length - m.coef.length));
        List<int[]> r = new ArrayList<>();
        for (int j = 0; j < z.k(); j++) for (int i = 0; i < m.coef.length; i++) if (Math.abs(m.coef[i][j]) / Math.sqrt(s[j][j] * xi[i][i]) < thres) r.add(new int[]{i, j});
        MtsTable t = new MtsTable("Joint test of small coefficients in a VAR(" + p + ")").fact("null", "the " + r.size() + " coefficients with |t| below " + thres + " are all zero");
        if (r.isEmpty()) return t.put("pvalue", Double.NaN).read("Every coefficient has |t| above " + thres + ".");
        double w = wald(r, m.coef, s, xi), pv = La.chi2p(w, r.size());
        return t.head("Wald", "df", "p-value").row(w, r.size(), pv).put("chi2", w).put("df", r.size()).put("pvalue", pv)
                .read(pv < 0.05 ? "They cannot all be dropped (5%)." : "They can be dropped together: refVAR(model, " + thres + ") estimates the smaller model.");
    }

    static MtsTable fevd(String[] names, double[][][] psi, double[][] sigma) {
        int k = names.length, h = psi.length;
        double[][] c = La.cholOrFail(sigma, "residual covariance matrix"), cum = new double[k][k];
        double[][][] sh = new double[h][k][k];
        for (int i = 0; i < h; i++) {
            double[][] w = La.mul(psi[i], c);
            for (int a = 0; a < k; a++) { double tot = 0; for (int b = 0; b < k; b++) { cum[a][b] += w[a][b] * w[a][b]; tot += cum[a][b]; } for (int b = 0; b < k; b++) sh[i][a][b] = 100 * cum[a][b] / tot; }
        }
        MtsTable t = new MtsTable("Forecast error variance decomposition").fact("shocks", "orthogonal, in the order " + String.join(", ", names)).decimals(2);
        String[] hd = new String[k + 2];
        hd[0] = "series"; hd[1] = "step";
        for (int j = 0; j < k; j++) hd[j + 2] = names[j] + " %";
        t.head(hd);
        for (int a = 0; a < k; a++) for (int i = 0; i < h; i++) { Object[] r = new Object[k + 2]; r[0] = i == 0 ? names[a] : ""; r[1] = i + 1; for (int b = 0; b < k; b++) r[b + 2] = sh[i][a][b]; t.row(r); }
        t.put("last", sh[h - 1]).read("Each row shows how much of the forecast error of a series comes from each shock. The order of the series matters.");
        t.chart = () -> MtsCharts.shares("Forecast error variance decomposition", names, sh);
        return t;
    }

    static MtsTable varmaCov(double[][][] ar, double[][][] ma, double[][] sigma, int lags) {
        int k = sigma.length;
        double rad = Space.spectral(ar);
        Estim.need(rad < 1, "the model is not stationary (largest root modulus " + Out.f(rad, 3) + "), so it has no autocovariances.");
        int trun = Math.max(120, (int) Math.min(5000, rad > 0 ? Math.ceil(-32 / Math.log(rad)) : 0)) + lags;
        double[][][] w = MtsModel.psi(ar, ma, k, trun), g = new double[lags + 1][k][k];
        for (int l = 0; l <= lags; l++) for (int i = 0; i + l <= trun; i++) g[l] = La.add(g[l], La.mul(La.mul(w[i + l], sigma), La.t(w[i])));
        String[] nm = new String[k];
        for (int i = 0; i < k; i++) nm[i] = "z" + (i + 1);
        double[][][] r = new double[lags + 1][k][k];
        MtsTable t = new MtsTable("Autocovariances and cross-correlations of a VARMA model");
        for (int l = 0; l <= lags; l++) { for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) r[l][i][j] = g[l][i][j] / Math.sqrt(g[0][i][i] * g[0][j][j]); t.print("Covariances, lag " + l, nm, nm, g[l]); }
        for (int l = 0; l <= lags; l++) t.print("Correlations, lag " + l, nm, nm, r[l]);
        return t.put("autocov", La.join(g)).put("ccm", La.join(r));
    }

    // ------------------------------------------------------------------ changing variance

    /** Q statistics of one series, its rank version, and their p-values. */
    static double[] archQ(double[] y, int m) {
        int n = y.length;
        double[] a = La.acf(y, m), b = La.acf(La.rank(y), m);
        double q = 0, r = 0, N = n;
        for (int l = 1; l <= m; l++) {
            q += a[l] * a[l] / (n - l);
            double mu = -(N - l) / (N * (N - 1));
            double v = (5 * Math.pow(N, 4) - (5.0 * l + 9) * Math.pow(N, 3) + 9.0 * (l - 2) * N * N + 2.0 * l * (5.0 * l + 8) * N + 16.0 * l * l) / (5 * (N - 1) * (N - 1) * N * N * (N + 1));
            r += (b[l] - mu) * (b[l] - mu) / v;
        }
        q *= N * (N + 2);
        return new double[]{q, La.chi2p(q, m), r, La.chi2p(r, m)};
    }

    static MtsTable archTest(String name, double[] y, int m) {
        double[] s = new double[y.length];
        for (int i = 0; i < s.length; i++) s[i] = y[i] * y[i];
        double[] r = archQ(s, m);
        return new MtsTable("ARCH test of " + name).fact("null", "constant variance; lags 1 to " + m).head("test", "statistic", "df", "p-value")
                .row("Q of squares", r[0], m, r[1]).row("Q of ranks", r[2], m, r[3]).put("pvalue", new double[][]{{r[1], r[3]}})
                .read(Math.min(r[1], r[3]) < 0.05 ? "The variance changes over time (5%)." : "No sign of a changing variance at 5%.");
    }

    /** The four portmanteau tests on squared (standardised) residuals: e2 holds the quadratic forms less k, w the series themselves. */
    static MtsTable arch4(String title, double[] e2, double[][] w, int m) {
        int n = w.length, k = w[0].length;
        double[] a = archQ(e2, m);
        double[][] sq = La.copy(w);
        for (double[] r : sq) for (int j = 0; j < k; j++) r[j] *= r[j];
        double q3 = ljung(sq, m)[m - 1], cut = La.quantile(e2, 0.95);
        List<double[]> keep = new ArrayList<>();
        for (int t = 0; t < n; t++) if (e2[t] <= cut) keep.add(sq[t]);
        double q4 = ljung(keep.toArray(new double[0][]), m)[m - 1];
        double[] pv = {a[1], a[3], La.chi2p(q3, k * k * m), La.chi2p(q4, k * k * m)};
        return new MtsTable(title).fact("null", "no dependence in the squares at lags 1 to " + m).head("test", "statistic", "df", "p-value")
                .row("Q(m) of the quadratic form", a[0], m, pv[0]).row("rank-based test", a[2], m, pv[1])
                .row("Qk(m) of all squares", q3, k * k * m, pv[2]).row("robust Qk(m), 5% trimmed", q4, k * k * m, pv[3])
                .put("statistics", new double[][]{{a[0], a[2], q3, q4}}).put("pvalue", new double[][]{pv});
    }

    static MtsTable marchTest(MtsData z, int m) {
        Estim.clean(z);
        double[][] c = La.center(z.x), ci = La.invSpd(La.cov(z.x));
        double[] e = new double[z.T()];
        for (int t = 0; t < e.length; t++) e[t] = La.dot(c[t], La.mul(ci, c[t])) - z.k();
        MtsTable t = arch4("Multivariate ARCH tests", e, z.x, m);
        double[] p = t.get("pvalue")[0];
        return t.read(p[1] < 0.05 && p[3] < 0.05 ? "The variances and covariances change over time: model them with EWMAvol, dccFit, BEKK11 or MCholV." : p[0] < 0.05 || p[1] < 0.05 || p[2] < 0.05 || p[3] < 0.05 ? "The tests disagree. The rank and robust tests are the ones to trust when the data have heavy tails." : "No sign of changing variances at 5%.");
    }

    static MtsTable mchDiag(double[][] at, double[][] sig, int m) {
        int n = at.length, k = at[0].length;
        Estim.need(sig.length == n && sig[0].length == k * k, "the volatility matrices must have " + n + " rows and " + k * k + " columns.");
        double[] e = new double[n];
        double[][] w = new double[n][];
        for (int t = 0; t < n; t++) {
            double[][] v = new double[k][k];
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) v[i][j] = sig[t][j * k + i];
            w[t] = La.mul(La.symPow(v, -0.5), at[t]);
            e[t] = La.dot(w[t], w[t]) - k;
        }
        MtsTable t = arch4("Checks of a multivariate volatility model", e, w, m);
        double[] p = t.get("pvalue")[0];
        return t.put("standardized", w).read(p[1] >= 0.05 && p[3] >= 0.05 ? "The rank and robust tests find no changing variance left (5%): the model describes the volatility well." : "Some changing variance is left at 5%.");
    }
}
