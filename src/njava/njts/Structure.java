package njava.njts;

import java.util.*;
import njava.Out;

/** Tools that find the structure of a VARMA model: extended cross-correlations, Kronecker indices, scalar components. */
final class Structure {
    private Structure() {}

    /** p-values of Q over lags l..m for l = 1..m, as MTS's revmq. */
    private static double[] tail(double[][] x, int m) {
        int n = x.length, k = x[0].length;
        double[][] c = La.center(x), gi = La.invSpd(La.cov(x));
        double[] q = new double[m], p = new double[m];
        double s = 0;
        for (int l = 1; l <= m; l++) {
            double[][] g = La.scale(La.cross(La.rows(c, l, n), La.rows(c, 0, n - l)), 1.0 / (n - 1));
            s += (double) n * n * La.trace(La.mul(La.mul(La.t(g), gi), La.mul(g, gi))) / (n - l);
            q[l - 1] = s;
        }
        for (int l = 0; l < m; l++) p[l] = La.chi2p(q[m - 1] - (l == 0 ? 0 : q[l - 1]), k * k * (m - l));
        return p;
    }

    static MtsTable eccm(MtsData z, int maxp, int maxq) {
        Estim.clean(z);
        int n = z.T(), k = z.k(), m = maxq + 1;
        Estim.need(maxp >= 1 && maxq >= 1, "maxp and maxq must be at least 1.");
        Estim.need(n > maxp + maxq + k * (maxp + maxq) + 5, n + " rows are too few for orders up to (" + maxp + ", " + maxq + ").");
        double[][] pv = new double[maxp + 1][];
        pv[0] = tail(z.x, m);
        for (int p = 1; p <= maxp; p++) {
            pv[p] = new double[m];
            double[][] y = La.rows(z.x, p, n), x = Estim.lagged(z.x, p, false, p), e = La.ols(x, y).res(), w = e;
            pv[p][0] = tail(e, m)[0];
            for (int j = 1; j <= maxq; j++) {                      // iterated regressions: each round adds one lag of the last residuals
                int r = y.length, kx = k * p;
                double[][] nx = new double[r - 1][x[0].length + k];
                for (int t = 1; t < r; t++) {
                    System.arraycopy(x[t], 0, nx[t - 1], 0, kx);
                    if (j > 1) System.arraycopy(x[t - 1], kx, nx[t - 1], kx, x[0].length - kx);
                    System.arraycopy(e[t - 1], 0, nx[t - 1], x[0].length, k);
                }
                y = La.rows(y, 1, r); x = nx;
                La.Ls o = La.ols(x, y);
                e = o.res();
                w = La.sub(y, La.mul(La.cols(x, 0, kx), Arrays.copyOf(o.b(), kx)));
                pv[p][j] = tail(w, m)[j];
            }
        }
        String[] hd = new String[maxq + 2];
        hd[0] = "p \\ q";
        for (int j = 0; j <= maxq; j++) hd[j + 1] = String.valueOf(j);
        MtsTable t = new MtsTable("Extended cross-correlation matrices").fact("series", String.join(", ", z.names)).fact("entries", "p-values: large values from (p, q) on suggest a VARMA(p,q)").head(hd);
        for (int p = 0; p <= maxp; p++) { Object[] r = new Object[maxq + 2]; r[0] = String.valueOf(p); for (int j = 0; j <= maxq; j++) r[j + 1] = pv[p][j]; t.row(r); }
        List<String> cand = new ArrayList<>();
        for (int s = 0; s <= maxp + maxq && cand.isEmpty(); s++) for (int p = 0; p <= Math.min(s, maxp); p++) {
            int q = s - p;
            if (q > maxq) continue;
            boolean ok = true;
            for (int i = 0; p + i <= maxp && q + i <= maxq && ok; i++) for (int j = q + i; j <= maxq; j++) ok &= pv[p + i][j] > 0.05;
            if (ok) cand.add("VARMA(" + p + "," + q + ")");
        }
        t.put("pEccm", pv);
        return t.read(cand.isEmpty() ? "No order in this range has a triangle of p-values above 5%." : "Smallest order with a triangle of p-values above 5%: " + String.join(", ", cand) + ".");
    }

    // ------------------------------------------------------------------ Kronecker indices

    private static double[][] beside(double[][] a, double[][] b, int col) {
        double[][] r = new double[a.length][];
        for (int i = 0; i < r.length; i++) { r[i] = Arrays.copyOf(a[i], a[i].length + 1); r[i][a[i].length] = b[i][col]; }
        return r;
    }

    static MtsTable kronid(MtsData z, int plag, double crit) {
        Estim.clean(z);
        int n = z.T(), k = z.k();
        if (plag < 1) plag = (int) Math.floor(Math.log(n)) + 1;
        Estim.need(n - plag > k * plag + k * 6, n + " rows are too few for a past of " + plag + " lags.");
        double[][] y = z.x, past = new double[n - plag][k * plag], fut = new double[n - plag][0];
        for (int t = 0; t < past.length; t++) for (int l = 0; l < plag; l++) System.arraycopy(y[t + plag - 1 - l], 0, past[t], l * k, k);
        int[] kd = new int[k];
        boolean[] found = new boolean[k];
        int left = k;
        MtsTable tb = new MtsTable("Kronecker indices").fact("series", String.join(", ", z.names)).fact("past", plag + " lags of every series; level " + Out.f(crit, 2)).head("h", "component", "small corr.", "test", "df", "p-value", "remark");
        for (int h = 0; left > 0 && h <= 20; h++) {
            int rows = n - plag - h;
            past = La.rows(past, 0, rows);
            fut = fut.length == 0 ? fut : La.rows(fut, 0, rows);
            double[][] now = La.rows(y, plag + h, n);
            for (int i = 0; i < k; i++) {
                if (found[i]) continue;
                double[][] f = beside(fut, now, i);
                La.Can c = La.cancor(past, f);
                int df = f[0].length, dp = k * plag, deg = dp - df + 1;
                if (deg < 1) { left = 0; break; }
                double r2 = c.cor()[df - 1] * c.cor()[df - 1], d = 1;
                if (h > 0) {
                    double[] a = La.acf(La.mul(f, La.col(c.yc(), df - 1)), h), b = La.acf(La.mul(past, La.col(c.xc(), df - 1)), h);
                    for (int l = 1; l <= h; l++) d += 2 * a[l] * b[l];
                }
                double st = -(n - 1 - 0.5 * (dp + df - 1)) * Math.log(1 - Math.min(r2 / d, 1 - 1e-12)), pv = La.chi2p(st, deg);
                boolean ok = pv > crit;
                tb.row(h, z.names[i] + (h == 0 ? "(t)" : "(t+" + h + ")"), Math.sqrt(r2), st, deg, pv, ok ? "index " + h : "");
                if (ok) { found[i] = true; kd[i] = h; left--; } else fut = f;
            }
        }
        for (int i = 0; i < k; i++) if (!found[i]) kd[i] = 20;
        double[] v = Arrays.stream(kd).asDoubleStream().toArray();
        return tb.put("index", new double[][]{v}).read("Kronecker indices: " + Arrays.toString(kd) + ". Next: Kronfit(z, " + Arrays.toString(kd).replaceAll("[\\[\\]]", "") + ").");
    }

    /** Layout of a VARMA model with the given Kronecker indices: which coefficients are free, zero or one. */
    static Layout kronLayout(int[] kd, boolean constant) {
        int k = kd.length, p = Arrays.stream(kd).max().orElse(0);
        Estim.need(p > 0, "at least one Kronecker index must be above 0.");
        Layout l = new Layout(k, constant, true, p, p);
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) {
            l.free[l.rowLead + j][i] = j < i && kd[j] > kd[i];
            for (int h = 1; h <= p; h++) {
                boolean in = h <= kd[i];
                l.free[l.rowMa + (h - 1) * k + j][i] = in;
                l.free[l.rowAr + (h - 1) * k + j][i] = in && !(kd[i] > kd[j] && h <= kd[i] - kd[j]);
            }
        }
        return l;
    }

    static MtsTable spec(String title, Layout l, String[] names) {
        int k = l.k;
        String[] hd = new String[k];
        MtsTable t = new MtsTable(title).fact("legend", "2 = estimated, 1 and 0 = fixed");
        double[][] a = new double[k][k], ar = new double[k][k * l.p], ma = new double[k][k * l.q];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) {
            a[i][j] = l.free[l.rowLead + j][i] ? 2 : l.leadFix[i][j];
            for (int h = 0; h < l.p; h++) ar[i][h * k + j] = l.free[l.rowAr + h * k + j][i] ? 2 : 0;
            for (int h = 0; h < l.q; h++) ma[i][h * k + j] = l.free[l.rowMa + h * k + j][i] ? 2 : 0;
        }
        t.decimals(0).print("Same-period matrix", names, names, a);
        for (int h = 0; h < l.p; h++) t.print("AR matrix, lag " + (h + 1), names, names, La.cols(ar, h * k, h * k + k));
        for (int h = 0; h < l.q; h++) t.print("MA matrix, lag " + (h + 1), names, names, La.cols(ma, h * k, h * k + k));
        return t.put("lead", a).put("PhiID", ar).put("ThetaID", ma);
    }

    static MtsModel kronfit(MtsData z, int[] kd, boolean constant) {
        Estim.need(kd.length == z.k(), "give one Kronecker index per series.");
        MtsModel m = Estim.varma(z, kronLayout(kd, constant), "KRON", "VARMA model by Kronecker indices", null, null);
        m.kdx = kd.clone();
        return m;
    }

    // ------------------------------------------------------------------ scalar components

    /** Canonical analysis between [z(t) .. z(t-m)] and [z(t-1-j) .. z(t-1-j-m-h)]. */
    private record Sca(double[] r2, double[] d, double[][] x, int k1) {}

    private static Sca sca(double[][] z, int m, int j, int h, double crit) {
        int n = z.length, k = z[0].length, first = m + j + h + 1, k1 = (m + 1) * k;
        double[][] y = new double[n - first][k1], p = new double[n - first][(m + 1 + h) * k];
        for (int t = first; t < n; t++) {
            for (int i = 0; i <= m; i++) System.arraycopy(z[t - i], 0, y[t - first], i * k, k);
            for (int i = 0; i <= m + h; i++) System.arraycopy(z[t - 1 - j - i], 0, p[t - first], i * k, k);
        }
        La.Can c = La.cancor(y, p);
        double[] r2 = new double[k1], d = new double[k1];
        double lim = Math.pow(La.qnorm(1 - crit / 2), 2) / n;
        double[][] xc = c.xc();
        for (int i = 0; i < k1; i++) {
            r2[i] = c.cor()[i] * c.cor()[i];
            d[i] = 1;
            if (j > 0 && r2[i] <= lim) {
                double[] a = La.acf(La.mul(y, La.col(xc, i)), j), b = La.acf(La.mul(p, La.col(c.yc(), i)), j);
                for (int l = 1; l <= j; l++) d[i] += 2 * a[l] * b[l];
            }
            double s = 0;
            for (double[] r : xc) s += r[i] * r[i];
            for (double[] r : xc) r[i] /= Math.sqrt(s);
        }
        return new Sca(r2, d, xc, k1);
    }

    static MtsTable scmid(MtsData z, int maxp, int maxq, int h, double crit) {
        Estim.clean(z);
        int n = z.T(), k = z.k();
        Estim.need(n > (maxp + maxq + h + 2) + 2 * k * (maxp + 1 + h), n + " rows are too few for orders up to (" + maxp + ", " + maxq + ").");
        double[][] a = new double[maxp + 1][maxq + 1], b = new double[maxp + 1][maxq + 1];
        for (int m = 0; m <= maxp; m++) for (int j = 0; j <= maxq; j++) {
            Sca c = sca(z.x, m, j, h, crit);
            double s = 0;
            for (int i = 1; i <= Math.min(c.k1, (j + 1) * k); i++) {
                int at = c.k1 - i;
                s -= (n - m - j) * Math.log(1 - Math.min(c.r2[at] / c.d[at], 0.999));
                if (La.chi2p(s, i * (i + h * k)) >= crit) a[m][j]++;
            }
            b[m][j] = m > 0 && j > 0 ? Math.min(a[m][j] - a[m - 1][j - 1], k) : a[m][j];
        }
        String[] rn = new String[maxp + 1], cn = new String[maxq + 1];
        for (int i = 0; i <= maxp; i++) rn[i] = "p = " + i;
        for (int i = 0; i <= maxq; i++) cn[i] = "q = " + i;
        String pick = "";
        for (int s = 0; s <= maxp + maxq && pick.isEmpty(); s++) for (int m = 0; m <= Math.min(s, maxp); m++) if (s - m <= maxq && b[m][s - m] >= k) pick += (pick.isEmpty() ? "" : " or ") + "VARMA(" + m + "," + (s - m) + ")";
        return new MtsTable("Scalar component models: overall order").fact("series", String.join(", ", z.names)).decimals(0).print("Number of zero canonical correlations", rn, cn, a).print("Diagonal differences", rn, cn, b)
                .put("Nmtx", a).put("DDmtx", b).read("Look for the upper left corner from which the differences equal " + k + " (the number of series)." + (pick.isEmpty() ? "" : " It suggests " + pick + ".") + " Next: SCMid2(z, p, q).");
    }

    static MtsTable scmid2(MtsData z, int maxp, int maxq, int h, double crit) {
        Estim.clean(z);
        int n = z.T(), k = z.k(), have = 0;
        List<int[]> seq = new ArrayList<>(), seen = new ArrayList<>(), ord = new ArrayList<>();
        for (int s = 0; s <= maxp + maxq; s++) for (int j = 0; j <= s; j++) if (s - j <= maxp && j <= maxq) seq.add(new int[]{s - j, j});
        List<double[][]> vec = new ArrayList<>();                 // for each order looked at, its new components (coefficients in columns)
        List<double[]> tr = new ArrayList<>();
        MtsTable t = new MtsTable("Scalar component models: components").fact("series", String.join(", ", z.names)).head("p", "q", "sq.corr.", "scale", "test", "df", "p-value", "new");
        for (int[] o : seq) {
            if (have >= k) break;
            int m = o[0], j = o[1];
            Sca c = sca(z.x, m, j, h, crit);
            int cnt = 0;
            double s = 0;
            List<Object[]> rows = new ArrayList<>();
            for (int i = 1; i <= Math.min(c.k1, (j + 1) * k); i++) {
                int at = c.k1 - i;
                double v = c.r2[at] / c.d[at];
                s -= (n - m - j) * Math.log(1 - Math.min(v >= 1 ? c.r2[at] : v, 1 - 1e-12));
                int df = i * (i + h * k);
                double pv = La.chi2p(s, df);
                if (pv >= crit) cnt++;
                rows.add(new Object[]{m, j, c.r2[at], c.d[at], s, df, pv, ""});
            }
            double[][] w = new double[c.k1][cnt];
            for (int i = 0; i < cnt; i++) for (int r = 0; r < c.k1; r++) w[r][i] = c.x[r][c.k1 - 1 - i];
            if (cnt > 0 && have > 0) {                              // take out components that follow from those of lower order
                double[][] old = new double[c.k1][0];
                for (int e = 0; e < seen.size(); e++) {
                    int dup = Math.min(m - seen.get(e)[0], j - seen.get(e)[1]);
                    double[][] g = vec.get(e);
                    if (dup < 0 || g[0].length == 0) continue;
                    for (int sh = 0; sh <= dup; sh++) {
                        double[][] pad = new double[c.k1][g[0].length];
                        for (int r = 0; r < g.length; r++) pad[r + sh * k] = g[r].clone();
                        old = La.cbind(old, pad);
                    }
                }
                int nOld = old[0].length;
                if (nOld >= cnt) w = new double[c.k1][0];
                else if (nOld > 0) w = apart(w, old);
            }
            int nw = Math.min(w[0].length, k - have);
            rows.get(rows.size() - 1)[7] = nw > 0 ? "+" + nw : "";
            for (Object[] r : rows) t.row(r);
            seen.add(o); vec.add(w);
            for (int i = 0; i < nw; i++) { ord.add(o); double[] v = new double[k]; for (int r = 0; r < k; r++) v[r] = w[r][i]; tr.add(v); }
            have += nw;
        }
        if (ord.isEmpty()) return t.put("SCMorder", new double[0][0]).read("No components were found up to order (" + maxp + ", " + maxq + "). Raise the orders.");
        double[][] tm = tr.toArray(new double[0][]), od = new double[ord.size()][2];
        String[] rn = new String[ord.size()];
        StringBuilder sc = new StringBuilder();
        for (int i = 0; i < rn.length; i++) { od[i][0] = ord.get(i)[0]; od[i][1] = ord.get(i)[1]; rn[i] = "SCM(" + ord.get(i)[0] + "," + ord.get(i)[1] + ")"; sc.append(i > 0 ? ", " : "").append(rn[i]); }
        t.print("Transformation matrix T (one component per row)", rn, z.names, tm).put("Tmatrix", tm).put("SCMorder", od);
        return t.read(have < k ? "Only " + have + " of " + k + " components were found: raise maxp or maxq." : "Components: " + sc + ". Next: SCMfit(z, orders, Tdx), where Tdx names for each component a series whose coefficient in T is large; its coefficient is set to 1.");
    }

    /** The part of the space of w that is least related to old: canonical correlations between both sets of vectors. */
    private static double[][] apart(double[][] w, double[][] old) {
        int c = w[0].length, r = old[0].length;
        double[][] qw = orth(w), qo = orth(old), g = La.mul(La.mul(La.t(qw), qo), La.mul(La.t(qo), qw));
        La.Eig e = La.symEig(g);
        double[][] pick = La.cols(e.vectors(), r, c), v = La.mul(qw, pick);
        for (int j = 0; j < v[0].length; j++) { double s = 0; for (double[] x : v) s += x[j] * x[j]; for (double[] x : v) x[j] /= Math.sqrt(s); }
        return v;
    }

    private static double[][] orth(double[][] a) {
        List<double[]> q = new ArrayList<>();
        for (int j = 0; j < a[0].length; j++) {
            double[] v = La.col(a, j);
            double before = Math.sqrt(La.dot(v, v));
            for (int pass = 0; pass < 2; pass++) for (double[] u : q) { double d = La.dot(u, v); for (int i = 0; i < v.length; i++) v[i] -= d * u[i]; }
            double nr = Math.sqrt(La.dot(v, v));
            if (nr > 1e-9 * before) { for (int i = 0; i < v.length; i++) v[i] /= nr; q.add(v); }
        }
        return La.t(q.toArray(new double[0][]));
    }

    static Layout scmLayout(int[][] ord, int[] tdx, boolean constant) {
        int k = ord.length, p = 0, q = 0;
        Estim.need(tdx.length == k, "Tdx needs one entry per component.");
        boolean[] seen = new boolean[k];
        for (int v : tdx) { Estim.need(v >= 1 && v <= k && !seen[v - 1], "Tdx must be a rearrangement of the numbers 1 to " + k + "."); seen[v - 1] = true; }
        for (int[] o : ord) { p = Math.max(p, o[0]); q = Math.max(q, o[1]); }
        Estim.need(p + q > 0, "at least one component must have an order above (0,0).");
        Layout l = new Layout(k, constant, true, p, q);
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) { l.leadFix[i][j] = j == tdx[i] - 1 ? 1 : 0; l.free[l.rowLead + j][i] = j != tdx[i] - 1; }
            for (int h = 0; h < p; h++) for (int j = 0; j < k; j++) l.free[l.rowAr + h * k + j][i] = h < ord[i][0];
            for (int h = 0; h < q; h++) for (int j = 0; j < k; j++) l.free[l.rowMa + h * k + j][i] = h < ord[i][1];
            for (int j = 0; j < k; j++) if (j != i) {
                int mm = Math.min(ord[i][0] - ord[j][0], ord[i][1] - ord[j][1]);
                if (j < i || mm >= 0) {     // equal orders both ways: neither component needs the other's lead series
                    for (int h = 0; h < mm; h++) l.free[l.rowMa + h * k + j][i] = false;
                    if (mm > -1) l.free[l.rowLead + tdx[j] - 1][i] = false;
                }
            }
        }
        return l;
    }

    static MtsModel scmfit(MtsData z, int[][] ord, int[] tdx, boolean constant) {
        Estim.need(ord.length == z.k(), "give one pair {p, q} per component; there must be " + z.k() + ".");
        MtsModel m = Estim.varma(z, scmLayout(ord, tdx, constant), "SCM", "VARMA model by scalar components", null, null);
        m.scms = ord;
        return m;
    }
}
