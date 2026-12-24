package njava.njts;

import java.util.*;

/** Estimation of the mean equations: VAR, VMA, VARMA, seasonal VARMA, Kronecker and scalar-component forms, VARX, regression, ECM. */
final class Estim {
    private Estim() {}

    static void need(boolean ok, String msg) { if (!ok) throw new IllegalArgumentException("NJTS: " + msg); }

    static void clean(MtsData z) {
        for (int j = 0; j < z.k(); j++) {
            double lo = Double.POSITIVE_INFINITY, hi = Double.NEGATIVE_INFINITY;
            for (double[] r : z.x) {
                need(!Double.isNaN(r[j]) && !Double.isInfinite(r[j]), z.names[j] + " has missing values. Drop them with complete(), or fill them with Vmiss.");
                lo = Math.min(lo, r[j]); hi = Math.max(hi, r[j]);
            }
            need(hi > lo, z.names[j] + " is constant, so it cannot be modelled.");
        }
    }

    // ------------------------------------------------------------------ VAR

    /** Regressors constant (optional) and lags 1..p for rows first..T-1. */
    static double[][] lagged(double[][] z, int p, boolean constant, int first) {
        int k = z[0].length, c = constant ? 1 : 0;
        double[][] x = new double[z.length - first][c + k * p];
        for (int t = first; t < z.length; t++) { double[] r = x[t - first]; if (constant) r[0] = 1; for (int l = 1; l <= p; l++) System.arraycopy(z[t - l], 0, r, c + (l - 1) * k, k); }
        return x;
    }

    /** Equation by equation least squares with zero restrictions; se uses each equation's own degrees of freedom when own is true. */
    static double[][][] eqOls(double[][] x, double[][] y, boolean[][] free, boolean own) {
        int n = x.length, k = y[0].length, m = x[0].length;
        double[][] b = new double[m][k], se = new double[m][k], e = La.copy(y);
        for (int j = 0; j < k; j++) {
            int[] ix = idx(free, j);
            if (ix.length == 0) continue;
            double[][] xs = new double[n][ix.length], yj = new double[n][1];
            for (int t = 0; t < n; t++) { yj[t][0] = y[t][j]; for (int i = 0; i < ix.length; i++) xs[t][i] = x[t][ix[i]]; }
            La.Ls o = La.ols(xs, yj);
            double s = 0;
            for (int t = 0; t < n; t++) { e[t][j] = o.res()[t][0]; s += e[t][j] * e[t][j]; }
            s /= own ? Math.max(1, n - ix.length) : n;
            for (int i = 0; i < ix.length; i++) { b[ix[i]][j] = o.b()[i][0]; se[ix[i]][j] = Math.sqrt(s * o.xxi()[i][i]); }
        }
        return new double[][][]{b, se, e};
    }

    static int[] idx(boolean[][] free, int j) { int[] r = new int[free.length]; int n = 0; for (int i = 0; i < r.length; i++) if (free[i][j]) r[n++] = i; return Arrays.copyOf(r, n); }

    static MtsModel var(MtsData z, int p, boolean constant, boolean[][] free) {
        clean(z);
        need(p >= 0, "the number of lags cannot be negative.");
        need(p + (constant ? 1 : 0) > 0, "a VAR(0) without a constant has nothing to estimate.");
        Layout l = new Layout(z.k(), constant, false, p, 0);
        if (free != null) l.free = shape(free, l.rows, z.k());
        double[][] x = lagged(z.x, p, constant, p), y = La.rows(z.x, p, z.T());
        double[][][] o = eqOls(x, y, l.free, true);
        MtsModel m = new MtsModel("VAR", "VAR(" + p + ") model", z, l);
        m.finish(o[0], o[1], o[2], La.scale(La.cross(o[2], o[2]), 1.0 / y.length));
        int np = 0;
        for (int i = constant ? 1 : 0; i < l.rows; i++) for (boolean f : l.free[i]) if (f) np++;
        m.criteria(np, z.T());
        m.logLik = -Gls.obj(o[2]);
        return m;
    }

    static boolean[][] shape(boolean[][] f, int rows, int k) {
        need(f.length == rows && f[0].length == k, "the matrix of free coefficients must be " + rows + " x " + k + " (terms in rows, equations in columns), not " + f.length + " x " + f[0].length + ".");
        boolean[][] c = new boolean[rows][];
        for (int i = 0; i < rows; i++) c[i] = f[i].clone();
        return c;
    }

    /** Drops the least significant coefficient of each equation in turn until all |t| reach the threshold. */
    static MtsModel refineVar(MtsModel m, double thres) {
        MtsData z = m.data;
        Layout l = m.layout;
        double[][] x = lagged(z.x, l.p, l.constant, l.p), y = La.rows(z.x, l.p, z.T());
        boolean[][] f = shape(l.free, l.rows, l.k);
        for (int j = 0; j < l.k; j++) while (true) {
            boolean[][] one = new boolean[l.rows][l.k];
            for (int i = 0; i < l.rows; i++) one[i][j] = f[i][j];
            if (idx(one, j).length == 0) break;
            double[][][] o = eqOls(x, y, one, true);
            int w = -1;
            double lo = Double.POSITIVE_INFINITY;
            for (int i = 0; i < l.rows; i++) if (f[i][j]) { double t = Math.abs(o[0][i][j] / o[1][i][j]); if (t < lo) { lo = t; w = i; } }
            if (w < 0 || lo >= thres) break;
            f[w][j] = false;
        }
        return var(z, l.p, l.constant, f);
    }

    /** AIC, BIC, HQ and Tiao-Box tests for lags 0..maxp; common = true uses the same rows for every lag. */
    static double[][] orders(double[][] z, int maxp, boolean common) {
        int n = z.length, k = z[0].length;
        double[][] r = new double[maxp + 1][6];
        double[] ld = new double[maxp + 1];
        for (int p = 0; p <= maxp; p++) {
            int first = common ? maxp : p, ne = n - first;
            double[][] y = La.rows(z, first, n), e = La.ols(lagged(z, p, true, first), y).res();
            ld[p] = La.logdet(La.scale(La.cross(e, e), 1.0 / ne));
            double N = common ? n : ne;
            r[p][0] = p;
            r[p][1] = ld[p] + 2.0 * p * k * k / N;
            r[p][2] = ld[p] + Math.log(N) * p * k * k / N;
            r[p][3] = ld[p] + 2 * Math.log(Math.log(N)) * p * k * k / N;
            r[p][4] = p == 0 ? 0 : (n - maxp - k * p - 1.5) * (ld[p - 1] - ld[p]);
            r[p][5] = p == 0 ? Double.NaN : La.chi2p(r[p][4], k * k);
        }
        return r;
    }

    static int best(double[][] r, int c) { int b = 0; for (int i = 1; i < r.length; i++) if (r[i][c] < r[b][c]) b = i; return b; }

    /** Residuals of a long VAR chosen by AIC, aligned with z (zeros in the first rows); used for starting values. */
    static double[][] longVar(double[][] z, int maxp, int[] order) {
        int k = z[0].length, n = z.length;
        maxp = Math.max(1, Math.min(maxp, (n - 2) / (2 * k + 1)));
        int p = Math.max(1, best(orders(z, maxp, true), 1));
        double[][] e = La.ols(lagged(z, p, true, p), La.rows(z, p, n)).res(), a = new double[n][k];
        System.arraycopy(e, 0, a, p, n - p);
        order[0] = p;
        return a;
    }

    // ------------------------------------------------------------------ VMA, VARMA, structural VARMA

    static MtsModel varma(MtsData z, Layout l, String kind, String title, double[][] start, String start2) {
        clean(z);
        int first = l.p == 0 && l.sp == 0 ? 0 : l.maxLag;
        need(z.T() - first > l.rows + 2, z.T() + " observations are too few for this model.");
        if (start == null) start = hannanRissanen(z.x, l);
        Gls.Resid f = v -> l.residuals(z.x, l.unpack(v), first, null);
        Gls.Resid inside = v -> { double[][] c = l.unpack(v); return root(l, c) > 1 ? null : l.residuals(z.x, c, first, null); };
        List<double[][]> starts = new ArrayList<>(); starts.add(start);
        if (l.q > 0) {                                                // further starts guard against a poor local optimum
            if (start2 != null) starts.add(hannanRissanen(z.x, l));
            starts.add(shrink(l, start, 0.3));
        }
        Gls g = null;
        for (double[][] s : starts) try { g = better(l, g, Gls.fit(f, l.pack(s), false)); } catch (IllegalArgumentException e) { if (s == start && l.q == 0) throw e; }
        need(g != null, "the likelihood cannot be computed at the starting values. Difference or rescale the series, or use a smaller model.");
        boolean edge = l.q > 0 && root(l, l.unpack(g.par)) > 1;
        if (edge) {                                                   // the maximum with an invertible MA part
            double[][] s = l.unpack(g.par);
            double r = root(l, s);
            for (int i = 0; i < 40 && root(l, s) > 0.98; i++) s = shrink(l, s, Math.min(0.95, 0.98 / r));
            g = Gls.fit(inside, l.pack(s));
        } else g = Gls.fit(f, g.par);
        MtsModel m = new MtsModel(kind, title, z, l);
        m.finish(l.unpack(g.par), l.unpack(g.se), g.res, La.scale(La.cross(g.res, g.res), 1.0 / g.res.length));
        int np = g.par.length;
        if (kind.equals("SCM")) for (int i = 0; i < l.k; i++) for (int j = 0; j < l.k; j++) if (l.free[l.rowLead + j][i]) np--;
        m.criteria(np, z.T());
        m.npar = g.par.length;
        m.logLik = g.logLik;
        m.converged = g.converged;
        return m;
    }

    private static double root(Layout l, double[][] c) {
        Layout.Red r = l.reduce(c);
        return r == null ? Double.POSITIVE_INFINITY : Space.spectral(Layout.dense(r.ma, l.maLags, l.k));
    }

    private static double[][] shrink(Layout l, double[][] c, double by) {
        double[][] s = La.copy(c);
        for (int i = l.rowMa; i < l.rowMa + l.k * l.q; i++) for (int j = 0; j < l.k; j++) s[i][j] *= by;
        return s;
    }

    /** The fit with the higher likelihood; an invertible one goes before one that is not. */
    private static Gls better(Layout l, Gls a, Gls b) {
        if (a == null) return b;
        boolean ia = root(l, l.unpack(a.par)) < 1, ib = root(l, l.unpack(b.par)) < 1;
        return ia != ib ? (ia ? a : b) : b.logLik > a.logLik + 1e-6 ? b : a;
    }

    static double[][] hannanRissanen(double[][] z, Layout l) {
        int n = z.length, k = l.k;
        int[] o = new int[1];
        double[][] a = longVar(z, l.p + l.q + 9, o), c = new double[l.rows][k];
        int first = o[0] + l.maxLag;
        while (n - first < l.rows + 3 && first > l.maxLag) first--;
        for (int i = 0; i < k; i++) {
            int[] ix = idx(l.free, i);
            if (ix.length == 0) continue;
            double[][] x = new double[n - first][ix.length], y = new double[n - first][1];
            for (int t = first; t < n; t++) {
                y[t - first][0] = l.lead ? La.dot(l.leadFix[i], z[t]) : z[t][i];
                for (int h = 0; h < ix.length; h++) {
                    int r = ix[h];
                    double v;
                    if (l.constant && r == 0) v = 1;
                    else if (r >= l.rowMa) v = -a[t - (r - l.rowMa) / k - 1][(r - l.rowMa) % k];
                    else if (r >= l.rowAr) v = z[t - (r - l.rowAr) / k - 1][(r - l.rowAr) % k];
                    else v = a[t][r - l.rowLead] - z[t][r - l.rowLead];
                    x[t - first][h] = v;
                }
            }
            double[][] b;
            try { b = La.ols(x, y).b(); }
            catch (IllegalArgumentException e) { b = new double[ix.length][1]; }
            for (int h = 0; h < ix.length; h++) c[ix[h]][i] = b[h][0];
        }
        return c;
    }

    static MtsModel refine(MtsModel m, double thres) {
        boolean[][] f = keep(m, thres);
        MtsModel r = m.kind.equals("VAR") ? refineVar(m, thres) : drop(m, f);
        boolean slow = false;
        if (!m.kind.equals("VAR") && m.count(m.free) - r.count(r.free) > 1 && La.chi2p(Math.max(0, 2 * (m.logLik - r.logLik)), m.count(m.free) - r.count(r.free)) < 0.05) {
            slow = true;                                              // together they matter: take them out one at a time
            r = m;
            while (true) {
                boolean[][] ok = keep(r, thres), one = shape(r.free, r.free.length, r.free[0].length);
                int a = -1, b = -1;
                for (int i = 0; i < ok.length; i++) for (int j = 0; j < ok[0].length; j++)
                    if (r.free[i][j] && !ok[i][j] && (a < 0 || Math.abs(r.coef[i][j] / r.se[i][j]) < Math.abs(r.coef[a][b] / r.se[a][b]))) { a = i; b = j; }
                if (a < 0) break;
                one[a][b] = false;
                r = drop(r, one);
            }
        }
        int d = m.count(m.free) - r.count(r.free);
        double lr = 2 * (m.logLik - r.logLik), pv = La.chi2p(Math.max(lr, 0), Math.max(d, 1));
        if (d > 0 && !Double.isNaN(lr)) r.note = d + (d == 1 ? " coefficient" : " coefficients") + " removed" + (slow ? " one at a time, since the data reject dropping all the weak ones together" : "") + "; likelihood ratio chi2(" + d + ") = " + njava.Out.f(Math.max(lr, 0), 3) + ", p-value " + njava.Out.f(pv, 4)
            + (pv < 0.05 ? ". The data reject this at 5%: use a lower threshold." : ". The data accept the smaller model.");
        else if (d == 0) r.note = "Every coefficient reaches |t| = " + thres + ", so nothing was removed.";
        if (!r.title.contains("refined")) r.title += ", refined";
        return r;
    }

    private static MtsModel drop(MtsModel m, boolean[][] f) {
        need(!m.kind.equals("ECM1") || m.wt != null, "this model cannot be refined.");
        switch (m.kind) {
            case "VARX": return varx(m.data, m.layout.p, m.xt, m.m, m.constant, f);
            case "REGTS": return regts(m.data, m.layout.p, m.xt, m.constant, f, m.coef);
            case "ECM1": return ecm1(m.data, m.p, m.wt, m.beta, m.ecmConst, f);
            case "ECM": return ecm(m.data, m.p, m.beta, m.ecmConst, f, m);
            case "SVARMA": return svarma(m.data, m.order, m.sorder, m.layout.s, m.constant, m.layout.swap, f, m.coef);
            default:
        }
        Layout o = m.layout, l = new Layout(o.k, o.constant, o.lead, o.p, o.q);
        l.free = f;
        l.leadFix = o.leadFix;
        need(l.count() > 0, "no coefficient reaches the threshold.");
        double[][] c = La.copy(m.coef);
        for (int i = 0; i < c.length; i++) for (int j = 0; j < l.k; j++) if (!l.free[i][j]) c[i][j] = 0;
        MtsModel r = varma(m.data, l, m.kind, m.title.replace(", refined", "") + ", refined", c, "refined");
        r.kdx = m.kdx; r.scms = m.scms;
        if (m.exact) r = exact(r);
        return r;
    }

    /** The free coefficients whose |t| reaches the threshold (1 for constants of VARMA models, as in MTS). */
    static boolean[][] keep(MtsModel m, double thres) {
        boolean[][] f = new boolean[m.coef.length][m.coef[0].length];
        for (int i = 0; i < f.length; i++) for (int j = 0; j < f[0].length; j++) {
            double t = Math.abs(m.coef[i][j] / m.se[i][j]);
            f[i][j] = m.free[i][j] && (Double.isNaN(t) || t >= (List.of("VARMA", "REGTS").contains(m.kind) && m.constant && i == 0 ? Math.min(1, thres) : thres));
        }
        return f;
    }

    /** Exact Gaussian maximum likelihood by the Kalman filter, starting from the conditional estimates. */
    static MtsModel exact(MtsModel m) {
        Layout l = m.layout;
        need(List.of("VAR", "VMA", "VARMA", "KRON", "SCM").contains(m.kind), "exact likelihood is available for VAR, VMA, VARMA, Kronecker and scalar-component models.");
        double[][] z = m.data.x;
        int k = l.k, np = l.count(), ns = k * (k + 1) / 2;
        double[][] ch = La.cholOrFail(m.Sigma, "covariance matrix of the residuals");
        double[] st = new double[np + ns], lo = Opt.fill(np + ns, Double.NEGATIVE_INFINITY), hi = Opt.fill(np + ns, Double.POSITIVE_INFINITY);
        System.arraycopy(l.pack(m.coef), 0, st, 0, np);
        for (int i = 0, h = np; i < k; i++) for (int j = 0; j <= i; j++, h++) { st[h] = ch[i][j]; if (i == j) lo[h] = 0; }
        java.util.function.ToDoubleFunction<double[]> f = v -> {
            Layout.Red r = l.reduce(l.unpack(v));
            if (r == null) return Double.POSITIVE_INFINITY;
            double[][] c = new double[k][k];
            for (int i = 0, h = np; i < k; i++) for (int j = 0; j <= i; j++, h++) c[i][j] = v[h];
            double[] mu = mean(l, r);
            if (mu == null) return Double.POSITIVE_INFINITY;
            double[][] y = La.copy(z);
            for (double[] a : y) for (int j = 0; j < k; j++) a[j] -= mu[j];
            if (r.ma.length > 0 && Space.spectral(r.ma) > 1.0) return Double.POSITIVE_INFINITY;
            return -Space.logLik(y, r.ar, r.ma, La.mul(c, La.t(c)), null, false);
        };
        if (l.q > 0) {                                                // away from a unit root in the MA part
            double[][] s = m.coef;
            for (int a = 0; a < 40 && root(l, s) > 0.95; a++) s = shrink(l, s, 0.97);
            System.arraycopy(l.pack(s), 0, st, 0, np);
        }
        for (int a = 0; a < 20 && Double.isInfinite(f.applyAsDouble(st)); a++) for (int i = 0; i < np; i++) st[i] *= 0.95;     // move inside the stationary region
        Opt o = Opt.min(f, st, lo, hi);
        double[] b = Arrays.copyOf(o.x, np), se = Arrays.copyOf(o.se, np);
        int first = l.p == 0 ? 0 : l.maxLag;
        Layout.Red red = l.reduce(l.unpack(b));
        double[][] c = new double[k][k];
        for (int i = 0, h = np; i < k; i++) for (int j = 0; j <= i; j++, h++) c[i][j] = o.x[h];
        double[] mu = mean(l, red);
        double[][] y = La.copy(z), e = new double[z.length][];
        for (double[] a : y) for (int j = 0; j < k; j++) a[j] -= mu[j];
        Space.logLik(y, red.ar, red.ma, La.mul(c, La.t(c)), e, false);      // one-step forecast errors
        e = Arrays.copyOfRange(e, first, e.length);
        MtsModel r = new MtsModel(m.kind, m.title.contains("exact") ? m.title : m.title + ", exact likelihood", m.data, l);
        r.finish(l.unpack(b), l.unpack(se), e, La.mul(c, La.t(c)));
        r.criteria(np, m.data.T());
        r.logLik = -o.value; r.exact = true; r.kdx = m.kdx; r.scms = m.scms; r.converged = o.converged;
        return r;
    }

    private static double[] mean(Layout l, Layout.Red r) {
        if (l.p == 0 || !l.constant) return r.c;
        double[][] s = La.eye(l.k);
        for (double[][] a : r.ar) s = La.sub(s, a);
        s = La.invOrNull(s);
        return s == null ? null : La.mul(s, r.c);
    }

    // ------------------------------------------------------------------ seasonal VARMA

    static MtsModel svarma(MtsData z, int[] order, int[] sorder, int s, boolean constant, boolean swap, boolean[][] free, double[][] start) {
        clean(z);
        need(order.length == 3 && sorder.length == 3, "give the orders as {p, d, q} and {P, D, Q}.");
        need(order[1] >= 0 && order[1] <= 2 && sorder[1] >= 0 && sorder[1] <= 1, "d can be 0, 1 or 2 and D can be 0 or 1.");
        need(s > Math.max(order[0], order[2]), "the season must be longer than p and q.");
        MtsData dz = z;
        for (int i = 0; i < order[1]; i++) dz = dz.diff();
        if (sorder[1] == 1) dz = dz.diff(s);
        if (order[1] + sorder[1] > 0 && constant && free == null) {     // after differencing a constant is kept only if some mean differs from zero
            boolean any = false;
            for (int j = 0; j < dz.k(); j++) { double[] c = dz.col(j + 1); double t = njava.Stats.mean(c) / (njava.Stats.sd(c) / Math.sqrt(c.length)); any |= Math.abs(t) > 1.97; }
            constant = any;
        }
        Layout l = new Layout(z.k(), constant, false, order[0], sorder[0], order[2], sorder[2], s, swap);
        need(l.maxLag > 0, "the model needs at least one AR or MA term.");
        need(dz.T() > l.maxLag + l.rows, dz.T() + " observations are left after differencing: too few for this model.");
        int k = l.k, n = dz.T();
        double[][] a = new double[n][k], c = new double[l.rows][k], x = dz.x;
        for (int j = 0; j < k; j++) {
            ArimaFit u = ArimaFit.fit(dz.names[j], La.col(x, j), new int[]{order[0], 0, order[2]}, new int[]{sorder[0], 0, sorder[2]}, s, null, null, true, false);
            for (int t = 0; t < n; t++) a[t][j] = u.residuals[t];
            for (int i = 0; i < l.p; i++) c[l.rowAr + i * k + j][j] = u.ar[i];
            for (int i = 0; i < l.sp; i++) c[l.rowSar + i * k + j][j] = u.sar[i];
            for (int i = 0; i < l.q; i++) c[l.rowMa + i * k + j][j] = u.ma[i];
            for (int i = 0; i < l.sq; i++) c[l.rowSma + i * k + j][j] = u.sma[i];
        }
        int pq = l.maxLag, nx = (constant ? 1 : 0) + k * (l.arLags.length + l.maLags.length), h0 = constant ? 1 : 0;
        if (n - pq > nx + 2) {                                            // effects between series from a regression on lags and univariate residuals
            double[][] r = new double[n - pq][nx];
            for (int t = pq; t < n; t++) {
                int h = 0;
                if (constant) r[t - pq][h++] = 1;
                for (int g : l.arLags) for (int j = 0; j < k; j++) r[t - pq][h++] = x[t - g][j];
                for (int g : l.maLags) for (int j = 0; j < k; j++) r[t - pq][h++] = a[t - g][j];
            }
            double[][] b = La.ols(r, La.rows(x, pq, n)).b();
            if (constant) c[0] = b[0].clone();
            int ma = h0 + k * l.arLags.length;
            for (int e = 0; e < k; e++) for (int j = 0; j < k; j++) if (e != j) {
                for (int i = 0; i < l.p; i++) c[l.rowAr + i * k + j][e] = b[h0 + i * k + j][e];
                for (int i = 0; i < l.sp; i++) c[l.rowSar + i * k + j][e] = b[h0 + (l.p + i * (1 + l.p)) * k + j][e];
                for (int i = 0; i < l.q; i++) c[l.rowMa + i * k + j][e] = -b[ma + i * k + j][e];
                for (int i = 0; i < l.sq; i++) c[l.rowSma + i * k + j][e] = -b[ma + (l.q + i * (1 + l.q)) * k + j][e];
            }
        }
        double[][] pre = La.rows(a, 0, pq);
        if (start != null) c = start;
        if (free != null) l.free = shape(free, l.rows, k);
        need(l.count() > 0, "no coefficient is left to estimate.");
        Gls.Resid f = v -> l.residuals(x, l.unpack(v), pq, pre);
        Gls g = Gls.fit(f, l.pack(c));
        MtsModel m = new MtsModel("SVARMA", "seasonal VARMA (" + order[0] + "," + order[1] + "," + order[2] + ")(" + sorder[0] + "," + sorder[1] + "," + sorder[2] + ")[" + s + "]" + (free != null ? ", refined" : ""), z, l);
        m.order = order; m.sorder = sorder;
        m.finish(l.unpack(g.par), l.unpack(g.se), g.res, La.scale(La.cross(g.res, g.res), 1.0 / g.res.length));
        m.criteria(g.par.length, n);
        m.logLik = g.logLik; m.converged = g.converged;
        return m;
    }

    // ------------------------------------------------------------------ VARX and regression with VAR errors

    static MtsModel varx(MtsData z, int p, MtsData xt, int lagx, boolean constant, boolean[][] free) {
        clean(z);
        need(xt.T() == z.T(), "z has " + z.T() + " rows and x has " + xt.T() + ". They must cover the same dates.");
        need(p >= 0 && lagx >= 0, "lags cannot be negative.");
        int first = Math.max(p, lagx), k = z.k(), kx = xt.k(), n = z.T();
        double[][] x = lagged(z.x, p, constant, first), e = new double[n - first][kx * (lagx + 1)];
        for (int t = first; t < n; t++) for (int l = 0; l <= lagx; l++) System.arraycopy(xt.x[t - l], 0, e[t - first], l * kx, kx);
        x = La.cbind(x, e);
        boolean[][] f = free;
        if (f == null) { f = new boolean[x[0].length][k]; for (boolean[] r : f) Arrays.fill(r, true); }
        double[][][] o = eqOls(x, La.rows(z.x, first, n), f, false);
        Layout l = new Layout(k, constant, false, p, 0);
        MtsModel m = new MtsModel("VARX", "VARX(" + p + "," + lagx + ") model", z, l);
        m.xt = xt; m.m = lagx;
        m.finish(o[0], o[1], o[2], La.scale(La.cross(o[2], o[2]), 1.0 / o[2].length), f, exo(l.terms(z.names), xt, lagx));
        m.criteria(MtsModel.count(f), n - first);
        m.logLik = -Gls.obj(o[2]);
        return m;
    }

    private static String[] exo(String[] t, MtsData x, int lagx) {
        int n = t.length;
        t = Arrays.copyOf(t, n + x.k() * (lagx + 1));
        for (int l = 0; l <= lagx; l++) for (String s : x.names) t[n++] = s + (l == 0 ? "(t)" : "(t-" + l + ")");
        return t;
    }

    /** z = c + B x + u, u a VAR(p): rows constant, x, then the lags of u. */
    static MtsModel regts(MtsData z, int p, MtsData xt, boolean constant, boolean[][] free, double[][] start) {
        clean(z);
        need(xt.T() == z.T(), "z has " + z.T() + " rows and x has " + xt.T() + ". They must cover the same dates.");
        int k = z.k(), n = z.T(), kx = xt.k() + (constant ? 1 : 0), rows = kx + k * p;
        double[][] x = constant ? La.cbind(ones(n), xt.x) : xt.x;
        if (start == null) {
            La.Ls o = La.ols(x, z.x);
            start = o.b();
            if (p > 0) start = La.rbind(start, La.ols(lagged(o.res(), p, false, p), La.rows(o.res(), p, n)).b());
        }
        boolean[][] f = free;
        if (f == null) { f = new boolean[rows][k]; for (boolean[] r : f) Arrays.fill(r, true); }
        boolean[][] ff = f;
        Gls.Resid h = v -> {
            double[][] c = unpack(v, ff), u = La.sub(z.x, La.mul(x, Arrays.copyOf(c, kx)));
            if (p == 0) return u;
            return La.sub(La.rows(u, p, n), La.mul(lagged(u, p, false, p), Arrays.copyOfRange(c, kx, rows)));
        };
        Gls g = Gls.fit(h, pack(start, f));
        MtsModel m = new MtsModel("REGTS", "Regression with VAR(" + p + ") errors", z, new Layout(k, constant, false, p, 0));
        m.xt = xt;
        String[] t = new String[rows];
        if (constant) t[0] = "CONST";
        for (int j = 0; j < xt.k(); j++) t[(constant ? 1 : 0) + j] = xt.names[j] + "(t)";
        for (int l = 0; l < p; l++) for (int j = 0; j < k; j++) t[kx + l * k + j] = "u." + z.names[j] + "(t-" + (l + 1) + ")";
        m.finish(unpack(g.par, f), unpack(g.se, f), g.res, La.scale(La.cross(g.res, g.res), 1.0 / g.res.length), f, t);
        m.criteria(g.par.length, n - p);
        m.logLik = g.logLik; m.converged = g.converged;
        return m;
    }

    static double[][] ones(int n) { double[][] o = new double[n][1]; for (double[] r : o) r[0] = 1; return o; }

    static double[] pack(double[][] c, boolean[][] f) {
        double[] v = new double[MtsModel.count(f)];
        int n = 0;
        for (int j = 0; j < f[0].length; j++) for (int i = 0; i < f.length; i++) if (f[i][j]) v[n++] = c[i][j];
        return v;
    }

    static double[][] unpack(double[] v, boolean[][] f) {
        double[][] c = new double[f.length][f[0].length];
        int n = 0;
        for (int j = 0; j < f[0].length; j++) for (int i = 0; i < f.length; i++) if (f[i][j]) c[i][j] = v[n++];
        return c;
    }

    // ------------------------------------------------------------------ error correction

    /** Changes, and regressors: lagged changes (after an optional constant), for rows max(p, 2) - 1 .. T-1. */
    private static double[][][] ecmData(double[][] z, int p, boolean constant) {
        int n = z.length, k = z[0].length, first = Math.max(p, 2) - 1;
        double[][] d = new double[n][k];
        for (int t = 1; t < n; t++) for (int j = 0; j < k; j++) d[t][j] = z[t][j] - z[t - 1][j];
        double[][] x = new double[n - first][(constant ? 1 : 0) + k * (p - 1)], lev = new double[n - first][];
        for (int t = first; t < n; t++) {
            int h = 0;
            if (constant) x[t - first][h++] = 1;
            for (int l = 1; l < p; l++) { System.arraycopy(d[t - l], 0, x[t - first], h, k); h += k; }
            lev[t - first] = z[t - 1];
        }
        return new double[][][]{La.rows(d, first, n), x, lev};
    }

    private static String[] ecmTerms(MtsData z, int r, int p, boolean constant) {
        List<String> t = new ArrayList<>();
        for (int i = 1; i <= r; i++) t.add("w" + i + "(t-1)");
        if (constant) t.add("CONST");
        for (int l = 1; l < p; l++) for (String s : z.names) t.add("d." + s + "(t-" + l + ")");
        return t.toArray(new String[0]);
    }

    /** ECM with the cointegrating series given: wt has one column per relation; beta (k x r) when it is known. */
    static MtsModel ecm1(MtsData z, int p, double[][] wt, double[][] beta, boolean constant, boolean[][] free) {
        clean(z);
        need(p >= 1, "the VAR order p must be at least 1.");
        int n = z.T(), k = z.k(), r = wt[0].length;
        double[][][] d = ecmData(z.x, p, constant);
        int first = n - d[0].length;
        double[] mean = La.means(wt);
        double[][] w = new double[n - first][r];
        for (int t = first; t < n; t++) for (int j = 0; j < r; j++) w[t - first][j] = wt[t - 1][j] - (constant ? 0 : mean[j]);
        double[][] x = La.cbind(w, d[1]);
        boolean[][] f = free;
        if (f == null) { f = new boolean[x[0].length][k]; for (boolean[] a : f) Arrays.fill(a, true); }
        double[][][] o = eqOls(x, d[0], f, false);
        MtsModel m = new MtsModel("ECM1", "Error correction model, given cointegration", z, new Layout(k, false, false, 0, 0));
        m.wt = wt; m.beta = beta; m.ecmConst = constant; m.p = p; m.rank = r; m.wmean = constant ? new double[r] : mean;
        m.finish(o[0], o[1], o[2], La.scale(La.cross(o[2], o[2]), 1.0 / o[2].length), f, ecmTerms(z, r, p, constant));
        m.criteria(MtsModel.count(f), n);
        m.logLik = -Gls.obj(o[2]);
        return m;
    }

    /** Joint maximum likelihood of the loadings, the cointegrating vectors (top block the identity) and the short-run part. */
    static MtsModel ecm(MtsData z, int p, double[][] beta0, boolean constant, boolean[][] free, MtsModel from) {
        clean(z);
        int k = z.k(), r = beta0[0].length;
        need(beta0.length == k, "beta must have one row per series (" + k + "), it has " + beta0.length + ".");
        need(r < k, "the number of cointegrating vectors must be below the number of series.");
        double[][] top = La.invOrNull(Arrays.copyOf(beta0, r));
        need(top != null, "the first " + r + " rows of beta must form an invertible matrix. Put the series in another order.");
        double[][] beta = La.mul(beta0, top);
        MtsModel s = from != null ? from : ecm1(z, p, La.mul(z.x, beta), beta, constant, null);
        double[][][] d = ecmData(z.x, p, constant);
        int rows = s.coef.length, nb = (k - r) * r;
        boolean[][] f = free;
        if (f == null) { f = new boolean[rows][k]; for (boolean[] a : f) Arrays.fill(a, true); }
        else for (int i = 0; i < r; i++) Arrays.fill(f[i], true);       // loadings are kept
        boolean[][] ff = f;
        double[] c0 = pack(s.coef, f), st = Arrays.copyOf(c0, c0.length + nb);
        for (int j = 0, h = c0.length; j < r; j++) for (int i = r; i < k; i++) st[h++] = beta[i][j];
        Gls.Resid h = v -> {
            double[][] c = unpack(Arrays.copyOf(v, c0.length), ff), b = betaOf(v, c0.length, k, r);
            return La.sub(La.sub(d[0], La.mul(La.mul(d[2], b), Arrays.copyOf(c, r))), La.mul(d[1], Arrays.copyOfRange(c, r, rows)));
        };
        Gls g = Gls.fit(h, st);
        MtsModel m = new MtsModel("ECM", "Error correction model, joint estimation", z, new Layout(k, false, false, 0, 0));
        m.ecmConst = constant; m.p = p; m.rank = r; m.wmean = new double[r];
        m.beta = betaOf(g.par, c0.length, k, r);
        m.betaSe = betaOf(g.se, c0.length, k, r);
        for (int i = 0; i < r; i++) for (int j = 0; j < r; j++) m.betaSe[i][j] = 0;
        m.wt = La.mul(z.x, m.beta);
        m.finish(unpack(Arrays.copyOf(g.par, c0.length), f), unpack(Arrays.copyOf(g.se, c0.length), f), g.res, La.scale(La.cross(g.res, g.res), 1.0 / g.res.length), f, ecmTerms(z, r, p, constant));
        m.criteria(g.par.length, z.T());
        m.logLik = g.logLik; m.converged = g.converged;
        return m;
    }

    private static double[][] betaOf(double[] v, int at, int k, int r) {
        double[][] b = new double[k][r];
        for (int i = 0; i < r; i++) b[i][i] = 1;
        for (int j = 0; j < r; j++) for (int i = r; i < k; i++) b[i][j] = v[at++];
        return b;
    }
}
