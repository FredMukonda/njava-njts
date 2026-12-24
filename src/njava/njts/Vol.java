package njava.njts;

import java.util.*;
import java.util.stream.IntStream;
import njava.Out;

/** Multivariate volatility models. */
final class Vol {
    private Vol() {}

    private static final double L2PI = Math.log(2 * Math.PI);

    /** log N(e; 0, s), or -infinity when s is not positive definite. */
    static double normal(double[] e, double[][] s) {
        double[][] c = La.chol(s);
        if (c == null) return Double.NEGATIVE_INFINITY;
        double[] u = La.fsolve(c, e);
        double l = -0.5 * (e.length * L2PI + La.dot(u, u));
        for (int i = 0; i < u.length; i++) l -= Math.log(c[i][i]);
        return l;
    }

    private static MtsData same(MtsData z, double[][] x) { return new MtsData(x, z.names, Arrays.copyOfRange(z.time, z.T() - x.length, z.T())); }

    /** Residuals of the mean equation: a VAR(p), or the series less their means. */
    static MtsData mean(MtsData z, int p, boolean include) { Estim.clean(z); return p > 0 ? Estim.var(z, p, true, null).residualData() : include ? z.center() : z; }

    // ------------------------------------------------------------------ exponential weights

    static MtsVol ewma(MtsData z, double lambda) {
        Estim.clean(z);
        Estim.need(lambda < 1, "lambda must be below 1; zero or a negative value asks for an estimate.");
        double[][] x = La.center(z.x), s0 = La.cov(x);
        double[] l = {lambda}, se = null;
        if (lambda <= 0) { Opt o = Opt.min(p -> -ewmaRun(x, s0, p[0], null), new double[]{0.94}, new double[]{0.01}, new double[]{0.99999}); l = o.x; se = o.se; }
        double[][] sig = new double[x.length + 1][];
        double ll = ewmaRun(x, s0, l[0], sig);
        MtsVol v = new MtsVol("Exponentially weighted volatility", z, Arrays.copyOf(sig, x.length));
        v.next = MtsVol.square(sig[x.length], z.k());
        v.logLik = ll;
        if (se != null) v.coef(new String[]{"lambda"}, l, se); else v.facts.add(Out.kv("lambda", Out.f(l[0], 4) + " (fixed)"));
        v.notes.add("Half of the weight falls on the last " + Math.round(Math.log(0.5) / Math.log(l[0])) + " periods.");
        return v;
    }

    private static double ewmaRun(double[][] x, double[][] s0, double lam, double[][] out) {
        double[][] s = La.copy(s0);
        int k = s.length;
        double l = 0;
        if (out != null) out[0] = MtsVol.stack(s);
        for (int t = 1; t <= x.length; t++) {
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) s[i][j] = (1 - lam) * x[t - 1][i] * x[t - 1][j] + lam * s[i][j];
            if (out != null) out[t] = MtsVol.stack(s);
            if (t < x.length) l += normal(x[t], s);
        }
        return l;
    }

    // ------------------------------------------------------------------ BEKK(1,1)

    static MtsVol bekk(MtsData z, boolean mean) {
        Estim.clean(z);
        int k = z.k(), n = z.T(), nm = mean ? k : 0, nc = k * (k + 1) / 2, np = nm + nc + 2 * k * k;
        Estim.need(k <= 4, "a BEKK model with " + k + " series has " + np + " coefficients. Use at most four series, or a DCC model.");
        double[] sd = new double[k], mu = La.means(z.x);
        double[][] c0 = La.cov(z.x), x = new double[n][k];
        for (int j = 0; j < k; j++) { sd[j] = Math.sqrt(c0[j][j]); for (int t = 0; t < n; t++) x[t][j] = z.x[t][j] / sd[j]; }
        double[][] v1 = La.cov(x), root = La.chol(v1);
        Opt best = null;
        for (double[] ab : new double[][]{{0.25, 0.95}, {0.35, 0.85}, {0.15, 0.97}}) {
            double[] st = new double[np];
            int h = 0;
            for (int j = 0; j < nm; j++) st[h++] = mu[j] / sd[j];
            double w = Math.sqrt(Math.max(0.02, 1 - ab[0] * ab[0] - ab[1] * ab[1]));
            for (int j = 0; j < k; j++) for (int i = j; i < k; i++) st[h++] = w * root[i][j];
            for (int m = 0; m < 2; m++) for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) st[h++] = i == j ? ab[m] : 0.01;
            try { Opt o = Opt.min(p -> -bekkRun(p, x, v1, mean, null), st, Opt.fill(np, Double.NEGATIVE_INFINITY), Opt.fill(np, Double.POSITIVE_INFINITY)); if (best == null || o.value < best.value - 1e-6) best = o; } catch (IllegalArgumentException ignored) {}
        }
        Estim.need(best != null, "the BEKK likelihood cannot be computed for these series.");
        double[] p = best.x, se = best.se;
        double[][] sig = new double[n + 1][];
        double ll = bekkRun(p, x, v1, mean, sig);
        for (int j = 0; j < k; j++) ll -= n * Math.log(sd[j]) - Math.log(sd[j]);
        for (double[] s : sig) for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) s[j * k + i] *= sd[i] * sd[j];
        double[] c = new double[np], e = new double[np], f = new double[np];
        String[] tm = new String[np];
        int h = 0;
        for (int j = 0; j < nm; j++) { f[h] = sd[j]; tm[h++] = "mu." + z.names[j]; }
        for (int j = 0; j < k; j++) { double sg = Math.signum(p[h]); for (int i = j; i < k; i++) { f[h] = sd[i] * sg; tm[h++] = "A0(" + (i + 1) + "," + (j + 1) + ")"; } }
        for (int m = 1; m <= 2; m++) { double sg = Math.signum(p[h]); for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) { f[h] = sd[i] / sd[j] * sg; tm[h++] = (m == 1 ? "A1(" : "B1(") + (i + 1) + "," + (j + 1) + ")"; } }
        for (int i = 0; i < np; i++) { c[i] = p[i] * f[i]; e[i] = se[i] * Math.abs(f[i]); }
        MtsData d = z;
        if (mean) { double[][] y = La.copy(z.x); for (double[] r : y) for (int j = 0; j < k; j++) r[j] -= c[j]; d = same(z, y); }
        MtsVol v = new MtsVol("BEKK(1,1) model", d, Arrays.copyOf(sig, n)).coef(tm, c, e);
        v.next = MtsVol.square(sig[n], k);
        v.logLik = ll;
        double[][] a1 = new double[k][k], b1 = new double[k][k], a0 = new double[k][k];
        h = nm;
        for (int j = 0; j < k; j++) for (int i = j; i < k; i++) a0[i][j] = c[h++];
        for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) a1[i][j] = c[h++];
        for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) b1[i][j] = c[h++];
        v.mats.put("A0", a0); v.mats.put("A1", a1); v.mats.put("B1", b1);
        double top = La.moduli(La.add(La.kron(a1, a1), La.kron(b1, b1)))[0];
        v.facts.add(Out.kv("model", "S(t) = A0 A0' + A1 a(t-1)a(t-1)' A1' + B1 S(t-1) B1'"));
        v.notes.add("Largest root of the volatility equation " + Out.f(top, 3) + (top < 1 ? ": volatility returns to its long-run level." : ": shocks to volatility do not die out."));
        return v;
    }

    private static double bekkRun(double[] p, double[][] x, double[][] v1, boolean mean, double[][] out) {
        int k = v1.length, h = 0, n = x.length;
        double[] mu = new double[k], e = new double[k], u = new double[k];
        if (mean) for (int j = 0; j < k; j++) mu[j] = p[h++];
        double[][] a0 = new double[k][k], a = new double[k][k], b = new double[k][k], s = La.copy(v1), w = new double[k][k];
        for (int j = 0; j < k; j++) for (int i = j; i < k; i++) a0[i][j] = p[h++];
        for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) a[i][j] = p[h++];
        for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) b[i][j] = p[h++];
        double[][] c = La.mul(a0, La.t(a0));
        double l = 0;
        if (out != null) out[0] = MtsVol.stack(s);
        for (int t = 1; t <= n; t++) {
            for (int j = 0; j < k; j++) e[j] = x[t - 1][j] - mu[j];
            for (int i = 0; i < k; i++) { u[i] = 0; for (int j = 0; j < k; j++) u[i] += a[i][j] * e[j]; }
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) { double q = 0; for (int m = 0; m < k; m++) q += b[i][m] * s[m][j]; w[i][j] = q; }
            double[][] ns = new double[k][k];
            for (int i = 0; i < k; i++) for (int j = 0; j <= i; j++) { double q = c[i][j] + u[i] * u[j]; for (int m = 0; m < k; m++) q += w[i][m] * b[j][m]; if (!(Math.abs(q) < 1e30)) return Double.NEGATIVE_INFINITY; ns[i][j] = ns[j][i] = q; }
            s = ns;
            if (out != null) out[t] = MtsVol.stack(s);
            if (t < n) { for (int j = 0; j < k; j++) e[j] = x[t][j] - mu[j]; l += normal(e, s); if (l == Double.NEGATIVE_INFINITY) return l; }
        }
        return l;
    }

    // ------------------------------------------------------------------ dynamic correlations

    /** First step of a DCC or copula model: a GARCH(1,1) for each series. */
    static MtsVol pre(MtsData z, boolean mean, int p, boolean t) {
        MtsData e = mean(z, p, mean);
        int k = e.k(), n = e.T(), m = t ? 4 : 3;
        Garch[] g = new Garch[k];
        IntStream.range(0, k).parallel().forEach(j -> g[j] = Garch.fit(La.col(e.x, j), t));
        double[][] sig = new double[n][k * k], st = new double[n][k], sd = new double[n][k], est = new double[k][m], ser = new double[k][m], nx = new double[k][k];
        double ll = 0;
        String[] tm = new String[k * m];
        double[] c = new double[k * m], s = new double[k * m];
        for (int j = 0; j < k; j++) {
            ll += g[j].logLik; est[j] = g[j].par; ser[j] = g[j].se; nx[j][j] = g[j].h[n];
            for (int i = 0; i < n; i++) { sig[i][j * k + j] = g[j].h[i]; sd[i][j] = Math.sqrt(g[j].h[i]); st[i][j] = g[j].z[i]; }
            for (int i = 0; i < m; i++) { tm[j * m + i] = new String[]{"omega.", "alpha.", "beta.", "df."}[i] + e.names[j]; c[j * m + i] = est[j][i]; s[j * m + i] = ser[j][i]; }
        }
        MtsVol v = new MtsVol("GARCH(1,1) of each series", e, sig).coef(tm, c, s);
        return finishPre(v, st, sd, est, ser, nx, ll, t);
    }

    private static MtsVol finishPre(MtsVol v, double[][] st, double[][] sd, double[][] est, double[][] ser, double[][] nx, double ll, boolean t) {
        v.next = nx; v.logLik = ll; v.single = true;
        v.mats.put("sresi", st); v.mats.put("marVol", sd); v.mats.put("est", est); v.mats.put("se.coef", ser);
        v.facts.add(Out.kv("innovations", t ? "standardised t" : "normal"));
        for (int j = 0; j < est.length; j++) v.notes.add(v.data.names[j] + ": persistence alpha + beta = " + Out.f(est[j][1] + est[j][2], 3) + ".");
        return v;
    }

    /** The standardised residuals of the first step as a data set. */
    static MtsData standardised(MtsVol pre) { return new MtsData(pre.get("sresi"), pre.data.names, pre.data.time); }

    static MtsVol dcc(MtsData r, String type, boolean tdist, int m0, MtsVol pre) {
        Estim.clean(r);
        int k = r.k(), n = r.T(), m = m0 < 2 ? k + 1 : m0;
        boolean tse = !type.toLowerCase().startsWith("e");
        Estim.need(k >= 2, "a DCC model needs at least two series.");
        Estim.need(!tse || m > k, "m must be larger than the number of series.");
        Estim.need(n > m + 20, n + " rows are too few.");
        double[][] x = r.x, r0 = La.cor(x);
        double[][][] loc = new double[n + 1][][];
        for (int t = tse ? m : 1; t <= n; t++) {
            if (tse) loc[t] = La.cor(La.rows(x, t - m, t));
            else { loc[t] = new double[k][k]; for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) loc[t][i][j] = x[t - 1][i] * x[t - 1][j]; }
        }
        int first = tse ? m : 1;
        java.util.function.ToDoubleFunction<double[]> f = p -> p[0] + p[1] >= 1 ? Double.POSITIVE_INFINITY : -dccRun(p, x, r0, loc, first, tse, null);
        double[] lo = tdist ? new double[]{1e-6, 1e-6, 2.05} : new double[]{1e-6, 1e-6}, hi = tdist ? new double[]{1, 1, 200} : new double[]{1, 1};
        Opt best = null;
        for (double[] s : new double[][]{{0.9, 0.02}, {0.7, 0.05}, {0.97, 0.01}}) { Opt o = Opt.min(f, tdist ? new double[]{s[0], s[1], 8} : s, lo, hi); if (best == null || o.value < best.value - 1e-6) best = o; }
        double[][] rho = new double[n + 1][];
        double ll = dccRun(best.x, x, r0, loc, first, tse, rho);
        String[] tm = tdist ? new String[]{"theta1 (past correlation)", "theta2 (news)", "df"} : new String[]{"theta1 (past correlation)", "theta2 (news)"};
        String title = "DCC model of " + (tse ? "Tse and Tsui" : "Engle");
        MtsVol v;
        if (pre == null) { v = new MtsVol(title, r, Arrays.copyOf(rho, n)); v.cor = true; v.next = MtsVol.square(rho[n], k); }
        else {
            double[][] sd = pre.get("marVol"), sig = new double[n][k * k], nx = MtsVol.square(rho[n], k);
            for (int t = 0; t < n; t++) for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) sig[t][j * k + i] = rho[t][j * k + i] * sd[t][i] * sd[t][j];
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) if (i != j) nx[i][j] *= Math.sqrt(pre.next[i][i] * pre.next[j][j]);
            for (int i = 0; i < k; i++) nx[i][i] = pre.next[i][i];
            v = new MtsVol(title, pre.data, sig);
            v.next = nx;
        }
        v.mats.put("rho.t", Arrays.copyOf(rho, n));
        v.coef(tm, best.x, best.se).logLik = ll;
        v.facts.add(Out.kv("innovations", tdist ? "multivariate t" : "normal"));
        if (tse) v.facts.add(Out.kv("news", "correlations of the last " + m + " periods"));
        v.show("Unconditional correlations", r.names, r.names, r0);
        v.notes.add("theta1 + theta2 = " + Out.f(best.x[0] + best.x[1], 3) + ": the closer to 1, the longer a change in correlation lasts.");
        return v;
    }

    private static double dccRun(double[] p, double[][] x, double[][] r0, double[][][] loc, int first, boolean tse, double[][] out) {
        int n = x.length, k = r0.length;
        double w = 1 - p[0] - p[1], l = 0, v = p.length > 2 ? p[2] : 0, c = v > 0 ? La.lgamma((v + k) / 2) - La.lgamma(v / 2) - k * Math.log((v - 2) * Math.PI) / 2 : 0;
        double[][] q = La.copy(r0), r = r0;
        if (out != null) for (int t = 0; t < first; t++) out[t] = MtsVol.stack(r0);
        for (int t = first; t <= n; t++) {
            double[][] nq = new double[k][k];
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) nq[i][j] = w * r0[i][j] + p[0] * q[i][j] + p[1] * loc[t][i][j];
            q = nq;
            r = tse ? q : La.cov2cor(q);
            if (out != null) out[t] = MtsVol.stack(r);
            if (t == n) break;
            if (v <= 0) l += normal(x[t], r);
            else {
                double[][] ch = La.chol(r);
                if (ch == null) return Double.NEGATIVE_INFINITY;
                double[] u = La.fsolve(ch, x[t]);
                l += c - (v + k) / 2 * Math.log1p(La.dot(u, u) / (v - 2));
                for (int i = 0; i < k; i++) l -= Math.log(ch[i][i]);
            }
            if (Double.isInfinite(l)) return l;
        }
        return l;
    }

    // ------------------------------------------------------------------ t copula with angles

    static int[][] angleIndex(int[] grp) {
        List<int[]> a = new ArrayList<>();
        int s = 0;
        for (int g = 0; g < grp.length; g++) {
            if (grp[g] > 1) a.add(new int[]{s, s + 1, g, g});
            int c = s + grp[g];
            for (int h = g + 1; h < grp.length; h++) { a.add(new int[]{s, c, g, h}); c += grp[h]; }
            s += grp[g];
        }
        return a.toArray(new int[0][]);
    }

    /** Angles of a correlation matrix whose blocks are constant. */
    static double[] angles(double[][] r, int[][] ix) {
        double[][] u = La.t(La.cholOrFail(r, "correlation matrix"));
        double[] th = new double[ix.length];
        for (int a = 0; a < th.length; a++) {
            int i = ix[a][0], j = ix[a][1];
            double s = 1;
            for (int l = 0; l < i; l++) s -= u[l][j] * u[l][j];
            th[a] = Math.acos(Math.max(-1, Math.min(1, u[i][j] / Math.sqrt(Math.max(s, 1e-300)))));
        }
        return th;
    }

    /** The upper triangular root of the correlation matrix with these angles; null when they do not give one. */
    static double[][] root(double[] th, int[][] ix, int[] grp) {
        int k = Arrays.stream(grp).sum(), ng = grp.length;
        int[] g = new int[k], start = new int[ng + 1];
        for (int i = 0; i < ng; i++) { start[i + 1] = start[i] + grp[i]; for (int j = start[i]; j < start[i + 1]; j++) g[j] = i; }
        double[][] ang = new double[ng][ng], u = new double[k][k], rho = new double[ng][ng];
        for (int a = 0; a < th.length; a++) ang[ix[a][2]][ix[a][3]] = th[a];
        for (int i = 0; i < k; i++) {
            double d = 1;
            for (int l = 0; l < i; l++) d -= u[l][i] * u[l][i];
            if (!(d > 1e-14)) return null;
            u[i][i] = Math.sqrt(d);
            boolean head = i == start[g[i]];
            for (int c = i + 1; c < k; c++) {
                if (head) {
                    double s = 1;
                    for (int l = 0; l < i; l++) s -= u[l][c] * u[l][c];
                    u[i][c] = Math.cos(ang[g[i]][g[c]]) * Math.sqrt(Math.max(s, 0));
                    double q = 0;
                    for (int l = 0; l <= i; l++) q += u[l][i] * u[l][c];
                    rho[g[i]][g[c]] = q;
                } else {
                    double q = rho[g[i]][g[c]];
                    for (int l = 0; l < i; l++) q -= u[l][i] * u[l][c];
                    u[i][c] = q / u[i][i];
                }
            }
        }
        return u;
    }

    /** Correlations averaged within the blocks that the groups define. */
    static double[][] blocks(double[][] r, int[] grp) {
        double[][] v = La.copy(r);
        int a = 0;
        for (int i = 0; i < grp.length; i++) {
            int b = a;
            for (int j = i; j < grp.length; j++) {
                double s = 0; int n = 0;
                for (int p = a; p < a + grp[i]; p++) for (int q = b; q < b + grp[j]; q++) if (p != q) { s += r[p][q]; n++; }
                if (n > 0) for (int p = a; p < a + grp[i]; p++) for (int q = b; q < b + grp[j]; q++) if (p != q) v[p][q] = v[q][p] = s / n;
                b += grp[j];
            }
            a += grp[i];
        }
        return v;
    }

    static MtsVol copula(MtsData r, double g1, double g2, int[] grp0, int m0, boolean est) {
        Estim.clean(r);
        int k = r.k(), n = r.T();
        int[] grp = grp0;
        if (grp == null) { grp = new int[k]; Arrays.fill(grp, 1); }
        Estim.need(Arrays.stream(grp).sum() == k, "the group sizes must add up to the number of series, " + k + ".");
        int[] G = grp;
        int[][] ix = angleIndex(G);
        int na = ix.length, m = m0 > 0 ? m0 : Math.max(na, k) + 1;
        Estim.need(n > m + 20, n + " rows are too few.");
        double[] th0 = angles(blocks(La.cor(r.x), G), ix);
        double[][] loc = new double[n + 1][];
        for (int t = m; t <= n; t++) loc[t] = angles(blocks(La.cor(La.rows(r.x, t - m, t)), G), ix);
        int np = 3 + (est ? na : 0);
        double[] st = new double[np], lo = new double[np], hi = new double[np];
        st[0] = 7; st[1] = g1; st[2] = g2;
        lo[0] = 5.1; hi[0] = 100; lo[1] = lo[2] = 1e-6; hi[1] = hi[2] = 1;
        for (int i = 3; i < np; i++) { st[i] = th0[i - 3]; lo[i] = 0.001; hi[i] = Math.PI - 0.001; }
        Opt o = Opt.min(p -> p[1] + p[2] >= 1 ? Double.POSITIVE_INFINITY : -copRun(p, r.x, th0, loc, m, ix, G, null, null), st, lo, hi);
        double[][] rho = new double[n + 1][], ang = new double[n + 1][];
        double ll = copRun(o.x, r.x, th0, loc, m, ix, G, rho, ang);
        String[] tm = new String[np];
        tm[0] = "df"; tm[1] = "lambda1 (past angle)"; tm[2] = "lambda2 (news)";
        for (int i = 3; i < np; i++) tm[i] = "angle " + (ix[i - 3][0] + 1) + "," + (ix[i - 3][1] + 1);
        MtsVol v = new MtsVol("Time-varying t copula", r, Arrays.copyOf(rho, n)).coef(tm, o.x, o.se);
        v.cor = true; v.logLik = ll; v.next = MtsVol.square(rho[n], k);
        v.mats.put("theta.t", Arrays.copyOf(ang, n)); v.mats.put("rho.t", Arrays.copyOf(rho, n));
        v.facts.add(Out.kv("news", "angles of the last " + m + " periods"));
        if (!est) v.facts.add(Out.kv("angles", "fixed at the sample correlations"));
        if (grp0 != null) v.facts.add(Out.kv("groups", Arrays.toString(G) + " series with equal correlations"));
        v.notes.add("lambda1 + lambda2 = " + Out.f(o.x[1] + o.x[2], 3) + ". A small df means that the series tend to have extreme values together.");
        if (o.x[0] < 5.15) v.notes.add("df stands at the lower limit of the search (5.1), so its standard deviation means nothing here.");
        return v;
    }

    private static double copRun(double[] p, double[][] x, double[] th0, double[][] loc, int m, int[][] ix, int[] grp, double[][] rho, double[][] ang) {
        int n = x.length, k = x[0].length, na = th0.length;
        double v = p[0], l = 0, c = La.lgamma((v + k) / 2) + (k - 1) * La.lgamma(v / 2) - k * La.lgamma((v + 1) / 2);
        double[] base = p.length > 3 ? Arrays.copyOfRange(p, 3, p.length) : th0, th = base;
        if (rho != null) { double[][] u = root(base, ix, grp); for (int t = 0; t < m; t++) { rho[t] = MtsVol.stack(La.mul(La.t(u), u)); ang[t] = base; } }
        for (int t = m; t <= n; t++) {
            double[] nt = new double[na];
            for (int i = 0; i < na; i++) nt[i] = (1 - p[1] - p[2]) * base[i] + p[1] * th[i] + p[2] * loc[t][i];
            th = nt;
            double[][] u = root(th, ix, grp);
            if (u == null) return Double.NEGATIVE_INFINITY;
            if (rho != null) { rho[t] = MtsVol.stack(La.mul(La.t(u), u)); ang[t] = th; }
            if (t == n) break;
            double q = 0, s = 0;
            double[] w = new double[k];
            for (int i = 0; i < k; i++) {
                w[i] = x[t][i];
                for (int j = 0; j < i; j++) w[i] -= u[j][i] * w[j];
                w[i] /= u[i][i];
                q += w[i] * w[i];
                l -= Math.log(u[i][i]);
                s += Math.log1p(x[t][i] * x[t][i] / (v - 2));
            }
            l += c - (v + k) / 2 * Math.log1p(q / (v - 2)) + (v + 1) / 2 * s;
        }
        return l;
    }

    // ------------------------------------------------------------------ Cholesky approach

    /** Recursive least squares without constant: coefficients and one-step errors after the first ist rows. */
    static double[][][] rls(double[] y, double[][] x, int ist) {
        int n = y.length, k = x[0].length;
        Estim.need(ist > k && ist < n, "the starting sample must have more than " + k + " rows and fewer than " + n + ".");
        double[][] x0 = La.rows(x, 0, ist), p = La.invSpd(La.cross(x0, x0)), beta = new double[n - ist][], e = new double[n - ist][1];
        double[] b = La.mul(p, La.col(La.cross(x0, col(Arrays.copyOf(y, ist))), 0));
        for (int t = ist; t < n; t++) {
            double[] px = La.mul(p, x[t]);
            double f = 1 + La.dot(x[t], px), u = y[t] - La.dot(x[t], b);
            for (int i = 0; i < k; i++) { b[i] += px[i] * u / f; for (int j = 0; j < k; j++) p[i][j] -= px[i] * px[j] / f; }
            beta[t - ist] = b.clone();
            e[t - ist][0] = u;
        }
        return new double[][][]{beta, e};
    }

    private static double[][] col(double[] v) { return ArimaFit.col(v); }

    static MtsVol cholesky(MtsData z, int size, double lambda, int p) {
        MtsData a = mean(z, p, true);
        int k = a.k(), n = a.T(), n1 = n - size;
        Estim.need(k >= 2, "the Cholesky approach needs at least two series.");
        Estim.need(size > k && n1 > 40, "size must be larger than the number of series and leave more than 40 rows.");
        Estim.need(lambda > 0 && lambda < 1, "lambda must lie between 0 and 1.");
        double[][] bt = new double[n1][k], vol = new double[n1 + 1][k], sig = new double[n1][];
        double[][][] B = new double[n1][k][k];                      // regression coefficients of each series on the ones before it
        String[] tm = new String[3 * k];
        double[] c = new double[3 * k], s = new double[3 * k];
        for (int i = 0; i < k; i++) {
            if (i > 0) {
                double[][] be = rls(La.col(a.x, i), La.cols(a.x, 0, i), size)[0];
                double[] m = La.means(be), sm = new double[i];
                for (int t = 0; t < n1; t++) for (int j = 0; j < i; j++) { sm[j] = t == 0 ? be[0][j] - m[j] : lambda * sm[j] + (1 - lambda) * (be[t - 1][j] - m[j]); B[t][i][j] = sm[j] + m[j]; }
            }
            for (int t = 0; t < n1; t++) { bt[t][i] = a.x[size + t][i]; for (int j = 0; j < i; j++) bt[t][i] -= B[t][i][j] * a.x[size + t][j]; }
            Garch g = Garch.fit(La.col(bt, i), false);
            for (int t = 0; t <= n1; t++) vol[t][i] = g.h[t];
            for (int j = 0; j < 3; j++) { tm[3 * i + j] = new String[]{"omega", "alpha", "beta"}[j] + (i + 1); c[3 * i + j] = g.par[j]; s[3 * i + j] = g.se[j]; }
        }
        for (int t = 0; t < n1; t++) {
            double[][] l = La.eye(k);
            for (int i = 1; i < k; i++) for (int j = 0; j < i; j++) l[i][j] = -B[t][i][j];
            double[][] w = La.lowerInv(l);
            sig[t] = MtsVol.stack(La.mul(La.mul(w, La.diag(vol[t])), La.t(w)));
        }
        double[][] beta = new double[n1][k * (k - 1) / 2];
        String[] bn = new String[beta[0].length];
        int h = 0;
        for (int i = 1; i < k; i++) for (int j = 0; j < i; j++) { for (int t = 0; t < n1; t++) beta[t][h] = B[t][i][j]; bn[h++] = a.names[i] + " on " + a.names[j]; }
        double[][] sum = new double[bn.length][];
        for (int i = 0; i < bn.length; i++) { double[] v = La.col(beta, i); sum[i] = new double[]{njava.Stats.mean(v), njava.Stats.min(v), njava.Stats.max(v), v[n1 - 1]}; }
        MtsData d = same(a, La.rows(a.x, size, n));
        MtsVol v = new MtsVol("Volatility by the Cholesky decomposition", d, sig).coef(tm, c, s);
        v.mats.put("betat", beta); v.mats.put("bt", bt); v.mats.put("Vol", Arrays.copyOf(vol, n1));
        v.facts.add(Out.kv("start", "the first " + size + " rows start the recursive regressions; lambda = " + Out.f(lambda, 2)));
        v.show("Time-varying regression coefficients", bn, new String[]{"mean", "min", "max", "last"}, sum);
        v.notes.add("Component i is series i less its regression on the series before it, so the order of the series matters.");
        return v;
    }

    // ------------------------------------------------------------------ GO-GARCH

    static MtsVol gogarch(MtsData z, String how) {
        Estim.clean(z);
        int k = z.k(), n = z.T();
        Estim.need(k >= 2 && k <= 10, "a GO-GARCH model takes two to ten series.");
        double[][] x = La.center(z.x), v0 = La.scale(La.cross(x, x), 1.0 / n), half = La.symPow(v0, 0.5), w = La.mul(x, La.symPow(v0, -0.5));
        boolean ml = how.equalsIgnoreCase("ml");
        double[][] u = ica(w);
        if (ml) {
            int na = k * (k - 1) / 2;
            double[][] u0 = u;
            java.util.function.ToDoubleFunction<double[]> f = a -> { double[][] y = La.mul(w, La.mul(u0, rotation(a, k))); double l = 0; for (int j = 0; j < k; j++) l -= Garch.fit(La.col(y, j), false).logLik; return l; };
            u = La.mul(u0, rotation(Opt.min(f, new double[na], Opt.fill(na, -Math.PI / 2), Opt.fill(na, Math.PI / 2)).x, k));
        }
        double[][] map = La.mul(half, u), y = La.mul(w, u);
        Garch[] g = new Garch[k];
        for (int j = 0; j < k; j++) {                               // sign: the largest weight of each component is positive
            int b = 0;
            for (int i = 1; i < k; i++) if (Math.abs(map[i][j]) > Math.abs(map[b][j])) b = i;
            if (map[b][j] < 0) { for (int i = 0; i < k; i++) { map[i][j] = -map[i][j]; u[i][j] = -u[i][j]; } for (double[] r : y) r[j] = -r[j]; }
            g[j] = Garch.fit(La.col(y, j), false);
        }
        double[][] sig = new double[n + 1][];
        for (int t = 0; t <= n; t++) { double[] h = new double[k]; for (int j = 0; j < k; j++) h[j] = g[j].h[t]; sig[t] = MtsVol.stack(La.mul(La.mul(map, La.diag(h)), La.t(map))); }
        String[] tm = new String[3 * k], cn = new String[k];
        double[] c = new double[3 * k], s = new double[3 * k];
        double ll = -n * La.logdet(v0) / 2;
        for (int j = 0; j < k; j++) { cn[j] = "y" + (j + 1); ll += g[j].logLik; for (int i = 0; i < 3; i++) { tm[3 * j + i] = new String[]{"omega.", "alpha.", "beta."}[i] + cn[j]; c[3 * j + i] = g[j].par[i]; s[3 * j + i] = g[j].se[i]; } }
        MtsVol v = new MtsVol("GO-GARCH(1,1) model", same(z, x), Arrays.copyOf(sig, n)).coef(tm, c, s);
        v.next = MtsVol.square(sig[n], k); v.logLik = ll;
        v.mats.put("U", u); v.mats.put("Z", map); v.mats.put("y", y);
        v.facts.add(Out.kv("components", ml ? "rotation by maximum likelihood" : "independent component analysis"));
        v.show("Linear map Z: series = Z times components", z.names, cn, map);
        double[][] y2 = La.copy(y);
        for (double[] r : y2) for (int j = 0; j < k; j++) r[j] *= r[j];
        v.show("Correlations of the squared components", cn, cn, La.cor(y2));
        v.notes.add("The model assumes independent components: correlations of the squares far from zero speak against it.");
        return v;
    }

    private static double[][] rotation(double[] a, int k) {
        double[][] r = La.eye(k);
        int h = 0;
        for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++, h++) { double[][] g = La.eye(k); g[i][i] = g[j][j] = Math.cos(a[h]); g[i][j] = -Math.sin(a[h]); g[j][i] = Math.sin(a[h]); r = La.mul(r, g); }
        return r;
    }

    /** Independent components of whitened data: fixed point iterations with log cosh, symmetric orthogonalisation, best of ten starts. */
    static double[][] ica(double[][] w) {
        int n = w.length, k = w[0].length;
        Random rn = new Random(1);
        double[][] best = null;
        double top = Double.NEGATIVE_INFINITY;
        for (int s = 0; s < 10; s++) {
            double[][] b = new double[k][k];
            for (double[] r : b) for (int j = 0; j < k; j++) r[j] = rn.nextGaussian();
            b = orth(b);
            for (int it = 0; it < 500; it++) {
                double[][] y = La.mul(w, b), gy = new double[n][k], nb;
                double[] d = new double[k];
                for (int t = 0; t < n; t++) for (int j = 0; j < k; j++) { gy[t][j] = Math.tanh(y[t][j]); d[j] += (1 - gy[t][j] * gy[t][j]) / n; }
                nb = La.scale(La.cross(w, gy), 1.0 / n);
                for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) nb[i][j] -= d[j] * b[i][j];
                nb = orth(nb);
                double gap = 0;
                for (int j = 0; j < k; j++) { double q = 0; for (int i = 0; i < k; i++) q += nb[i][j] * b[i][j]; gap = Math.max(gap, Math.abs(Math.abs(q) - 1)); }
                b = nb;
                if (gap < 1e-10) break;
            }
            double[][] y = La.mul(w, b);
            double c = 0;
            for (int j = 0; j < k; j++) { double m = 0; for (int t = 0; t < n; t++) { double a = Math.abs(y[t][j]); m += (a + Math.log1p(Math.exp(-2 * a)) - Math.log(2)) / n; } c += (m - 0.374567) * (m - 0.374567); }
            if (c > top + 1e-12) { top = c; best = b; }
        }
        return best;
    }

    private static double[][] orth(double[][] b) { return La.mul(b, La.symPow(La.cross(b, b), -0.5)); }

    // ------------------------------------------------------------------ principal volatility components

    static MtsTable comVol(MtsData z, int m, int p, boolean stand) {
        MtsData e = mean(z, p, true);
        int n = e.T(), k = e.k();
        double[][] half = La.symPow(La.cov(e.x), -0.5), x = La.mul(e.x, half), a = new double[k][k];
        int kk = k * (k + 1) / 2;
        double[][] prod = new double[n][kk];
        for (int t = 0; t < n; t++) { int h = 0; for (int i = 0; i < k; i++) for (int j = i; j < k; j++) prod[t][h++] = x[t][i] * x[t][j]; }
        for (int l = 1; l <= m; l++) {
            double[][] c = La.scale(La.cross(La.center(La.rows(prod, l, n)), La.center(La.rows(prod, 0, n - l))), 1.0 / (n - l - 1));
            double w = (double) (n - l) / n * (n - l) / n;
            for (int g = 0; g < kk; g++) {
                double[][] s = new double[k][k];
                int h = 0;
                for (int i = 0; i < k; i++) for (int j = i; j < k; j++, h++) s[i][j] = s[j][i] = c[h][g] * w;
                a = La.add(a, La.mul(s, s));
            }
        }
        if (stand) a = La.cov2cor(a); else a = La.scale(a, 1.0 / kk);
        La.Eig g = La.symEig(a);
        double[][] mm = La.mul(half, g.vectors());
        for (int j = 0; j < k; j++) { double s = 0; for (double[] r : mm) s += r[j] * r[j]; for (double[] r : mm) r[j] /= Math.sqrt(s); }
        double[][] y = La.mul(e.x, mm);
        double tot = Arrays.stream(g.values()).sum();
        MtsTable t = new MtsTable("Principal volatility components").fact("series", String.join(", ", z.names)).fact("lags", m + (p > 0 ? "; mean equation VAR(" + p + ")" : "")).head("component", "eigenvalue", "share", "F(10)", "p(10)", "F(20)", "p(20)", "F(30)", "p(30)");
        String[] cn = new String[k];
        int none = 0;
        double[][] ft = new double[k][6];
        for (int j = 0; j < k; j++) {
            cn[j] = "comp" + (j + 1);
            for (int i = 0; i < 3; i++) { int q = 10 * (i + 1); if (n > 3 * q + 10) { double[] f = archF(La.col(y, j), q); ft[j][2 * i] = f[0]; ft[j][2 * i + 1] = f[1]; } else ft[j][2 * i] = ft[j][2 * i + 1] = Double.NaN; }
            t.row(cn[j], g.values()[j], g.values()[j] / tot, ft[j][0], ft[j][1], ft[j][2], ft[j][3], ft[j][4], ft[j][5]);
            if (ft[j][1] > 0.05) none++;
        }
        t.print("Transformation matrix M (components = residuals times M)", z.names, cn, mm).put("M", mm).put("values", new double[][]{g.values()}).put("vectors", g.vectors()).put("residuals", e.x).put("components", y).put("tests", ft);
        MtsData comp = new MtsData(y, cn, e.time);
        t.chart = () -> MtsCharts.series("Principal volatility components", comp);
        return t.read(none == 0 ? "Every component has ARCH effects at 5% (10 lags): the series share no common volatility." : none + " of " + k + " components show no ARCH effects at 5% (10 lags): " + (k - none) + " common volatility component" + (k - none == 1 ? "" : "s") + " drive the " + k + " series.");
    }

    /** F test of ARCH effects with m lags. */
    static double[] archF(double[] x, int m) {
        int n = x.length, r = n - m;
        double[][] d = new double[r][m + 1], y = new double[r][1];
        double mean = 0;
        for (int t = m; t < n; t++) { d[t - m][0] = 1; y[t - m][0] = x[t] * x[t]; mean += x[t] * x[t] / r; for (int l = 1; l <= m; l++) d[t - m][l] = x[t - l] * x[t - l]; }
        double[][] e = La.ols(d, y).res();
        double ssr = 0, tot = 0;
        for (int t = 0; t < r; t++) { ssr += e[t][0] * e[t][0]; tot += (y[t][0] - mean) * (y[t][0] - mean); }
        double f = (tot - ssr) / m / (ssr / (r - m - 1));
        return new double[]{f, 1 - new org.hipparchus.distribution.continuous.FDistribution(m, r - m - 1).cumulativeProbability(f)};
    }
}
