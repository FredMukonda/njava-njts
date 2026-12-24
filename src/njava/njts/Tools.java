package njava.njts;

import java.util.*;
import njava.Out;

/** Missing values, simulation, Bayesian VAR, multivariate regression and small matrix helpers. */
final class Tools {
    private Tools() {}

    /** Estimates missing values at one date from the values before and after it, given the AR form of a model. pi[l] is the weight of lag l + 1. */
    static MtsTable missing(MtsData z, double[][][] pi, double[] c, double[][] sigma, int t0, int[] mdx) {
        int k = z.k(), n = z.T(), L = pi.length, at = t0 - 1;
        Estim.need(at >= 0 && at < n, "the date must be a row between 1 and " + n + ".");
        Estim.need(mdx == null || mdx.length == k, "mdx needs one entry per series: 1 = observed, 0 = missing.");
        List<Integer> miss = new ArrayList<>();
        for (int j = 0; j < k; j++) if (mdx == null || mdx[j] == 0) miss.add(j);
        Estim.need(!miss.isEmpty(), "no value is marked as missing.");
        Estim.need(at >= L || at > 0, "there must be values before the missing one.");
        double[][] x = La.copy(z.x), w = La.symPow(sigma, -0.5);
        for (int j : miss) x[at][j] = 0;
        List<double[]> X = new ArrayList<>(), Y = new ArrayList<>();
        for (int i = 0; i <= L && at + i < n; i++) {               // residual at + i = base + J times the missing values
            double[] r = x[at + i].clone();
            for (int j = 0; j < k; j++) r[j] -= c[j];
            for (int l = 1; l <= L && at + i - l >= 0; l++) { double[] v = La.mul(pi[l - 1], x[at + i - l]); for (int j = 0; j < k; j++) r[j] -= v[j]; }
            double[][] J = i == 0 ? La.eye(k) : La.scale(pi[i - 1], -1), wj = La.mul(w, J);
            double[] wr = La.mul(w, r);
            for (int j = 0; j < k; j++) { double[] a = new double[miss.size()]; for (int h = 0; h < a.length; h++) a[h] = -wj[j][miss.get(h)]; X.add(a); Y.add(new double[]{wr[j]}); }
        }
        double[][] xx = X.toArray(new double[0][]), yy = Y.toArray(new double[0][]), v = La.invSpd(La.cross(xx, xx)), b = La.mul(v, La.cross(xx, yy));
        MtsTable t = new MtsTable("Estimates of missing values").fact("date", "row " + t0 + " (" + MtsData.tm(z.time[at]) + ")").head("series", "estimate", "std.err.", "value in the data");
        double[][] e = new double[miss.size()][1];
        for (int h = 0; h < e.length; h++) { e[h][0] = b[h][0]; t.row(z.names[miss.get(h)], b[h][0], Math.sqrt(v[h][h]), z.x[at][miss.get(h)]); }
        return t.put("est", e).read("The values in the data at this date were not used for the estimates.");
    }

    static MtsTable mlm(MtsData y, MtsData x, boolean constant) {
        Estim.clean(y); Estim.clean(x);
        Estim.need(y.T() == x.T(), "y has " + y.T() + " rows and x has " + x.T() + ".");
        MtsModel m = Estim.varx(y, 0, x, 0, constant, null);
        double[][] s = La.scale(La.cross(m.residuals, m.residuals), 1.0 / (y.T() - m.coef.length)), se = La.copy(m.se);
        String[] hd = new String[y.k() + 1];
        hd[0] = "";
        System.arraycopy(y.names, 0, hd, 1, y.k());
        MtsTable t = new MtsTable("Multivariate linear regression").fact("rows", String.valueOf(y.T())).head(hd);
        for (int i = 0; i < m.terms.length; i++) {
            Object[] a = new Object[hd.length], b = new Object[hd.length];
            a[0] = m.terms[i]; b[0] = "";
            for (int j = 0; j < y.k(); j++) { double v = m.se[i][j]; a[j + 1] = m.coef[i][j]; b[j + 1] = "(" + MtsTable.cell(v, 4) + ")"; }
            t.row(a).row(b);
        }
        return t.print("Residual covariance matrix", y.names, y.names, s).put("beta", m.coef).put("se.beta", se).put("sigma", s).put("residuals", m.residuals).read("Standard deviations in brackets. If the residuals depend on their past, use REGts(y, p, x) instead.");
    }

    /** Bayesian VAR with a normal-inverse Wishart prior: precision C, scale V0 with n0 degrees of freedom, prior mean Phi0. */
    static MtsModel bvar(MtsData z, int p, double[][] C, double[][] V0, double n0, double[][] Phi0, boolean constant) {
        Estim.clean(z);
        int k = z.k(), n = z.T() - p, m = k * p + (constant ? 1 : 0);
        Estim.need(C.length == m, "the prior precision C must be " + m + " x " + m + " (one row per term of an equation).");
        Estim.need(V0.length == k, "V0 must be " + k + " x " + k + ".");
        double[][] b0 = Phi0 == null ? new double[m][k] : Phi0, x = Estim.lagged(z.x, p, constant, p), y = La.rows(z.x, p, z.T());
        double[][] wi = La.invSpd(La.add(La.cross(x, x), C)), b = La.mul(wi, La.add(La.cross(x, y), La.mul(C, b0))), e = La.sub(y, La.mul(x, b)), d = La.sub(b, b0);
        double[][] s = La.scale(La.add(V0, La.add(La.cross(e, e), La.mul(La.cross(d, C), d))), 1.0 / (n0 + n - k - 1)), se = new double[m][k];
        for (int i = 0; i < m; i++) for (int j = 0; j < k; j++) se[i][j] = Math.sqrt(s[j][j] * wi[i][i]);
        MtsModel r = new MtsModel("BVAR", "Bayesian VAR(" + p + ") model", z, new Layout(k, constant, false, p, 0));
        r.finish(b, se, e, s);
        r.criteria(k * k * p, z.T());
        r.logLik = -Gls.obj(e);
        return r;
    }

    /** VAR with chosen lags only, for example 1, 2 and 12. */
    static boolean[][] onlyLags(int k, int[] lags, int max, boolean constant) {
        int c = constant ? 1 : 0;
        boolean[][] f = new boolean[c + k * max][k];
        if (constant) Arrays.fill(f[0], true);
        for (int l : lags) { Estim.need(l >= 1, "lags start at 1."); for (int i = 0; i < k; i++) Arrays.fill(f[c + (l - 1) * k + i], true); }
        return f;
    }

    static boolean[][] mask(int[][] fixed) { boolean[][] f = new boolean[fixed.length][]; for (int i = 0; i < f.length; i++) { f[i] = new boolean[fixed[i].length]; for (int j = 0; j < f[i].length; j++) f[i][j] = fixed[i][j] != 0; } return f; }

    static double[][][] mats(double[][] a, int k, String what) {
        if (a == null || a.length == 0) return new double[0][][];
        Estim.need(a.length == k && a[0].length % k == 0, what + " must have " + k + " rows and " + k + " columns per lag.");
        return La.blocks(a, k);
    }

    static MtsData simulate(int n, double[] c, double[][] phi, double[][] theta, double[][] sigma, int skip, long seed) {
        int k = sigma.length;
        double[][][] a = mats(phi, k, "Phi"), b = mats(theta, k, "Theta");
        double r = Space.spectral(a);
        Estim.need(r < 1, "the AR part is not stationary: its largest root modulus is " + Out.f(r, 3) + ".");
        double[][] ch = La.cholOrFail(sigma, "sigma"), z = new double[n + skip][k], e = new double[n + skip][];
        Random g = new Random(seed);
        for (int t = 0; t < n + skip; t++) {
            double[] u = new double[k];
            for (int j = 0; j < k; j++) u[j] = g.nextGaussian();
            e[t] = La.mul(ch, u);
            for (int j = 0; j < k; j++) z[t][j] = e[t][j] + (c == null ? 0 : c[j]);
            for (int l = 0; l < a.length && l < t; l++) { double[] v = La.mul(a[l], z[t - l - 1]); for (int j = 0; j < k; j++) z[t][j] += v[j]; }
            for (int l = 0; l < b.length && l < t; l++) { double[] v = La.mul(b[l], e[t - l - 1]); for (int j = 0; j < k; j++) z[t][j] -= v[j]; }
        }
        return new MtsData(La.rows(z, skip, n + skip), null, null);
    }

    /** Responses of a VARX model to a one-time unit change of each explanatory series. */
    static double[][][] exoResponses(MtsModel m, int h) {
        int k = m.data.k(), kx = m.xt.k();
        double[][][] w = m.psi(h), r = new double[h + 1][k][kx];
        for (int i = 0; i <= h; i++) for (int l = 0; l <= Math.min(i, m.m); l++) r[i] = La.add(r[i], La.mul(w[i - l], La.cols(m.beta, l * kx, (l + 1) * kx)));
        return r;
    }

    static double[] vech(double[][] m) { double[] v = new double[m.length * (m.length + 1) / 2]; int h = 0; for (int j = 0; j < m.length; j++) for (int i = j; i < m.length; i++) v[h++] = m[i][j]; return v; }

    static double[][] unvech(double[] v) {
        int k = (int) Math.round((Math.sqrt(8.0 * v.length + 1) - 1) / 2);
        Estim.need(k * (k + 1) / 2 == v.length, v.length + " numbers do not fill the lower half of a square matrix.");
        double[][] m = new double[k][k];
        int h = 0;
        for (int j = 0; j < k; j++) for (int i = j; i < k; i++) m[i][j] = m[j][i] = v[h++];
        return m;
    }

    /** Coefficients of (1 - sum a B^i)(1 - sum b B^j), again written with minus signs. */
    static double[][][] product(double[][][] a, double[][][] b, int k) {
        double[][][] r = new double[a.length + b.length][k][k];
        for (int i = 0; i < a.length; i++) r[i] = La.add(r[i], a[i]);
        for (int j = 0; j < b.length; j++) { r[j] = La.add(r[j], b[j]); for (int i = 0; i < a.length; i++) r[i + j + 1] = La.sub(r[i + j + 1], La.mul(a[i], b[j])); }
        return r;
    }
}
