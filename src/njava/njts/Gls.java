package njava.njts;

import java.util.stream.IntStream;

/**
 * Conditional maximum likelihood for models that turn parameters into a residual matrix. The covariance matrix of the residuals is
 * concentrated out, so the criterion is n/2 log|R'R/n|, and each step is a generalised least squares (Gauss-Newton) step with
 * Levenberg-Marquardt damping.
 */
final class Gls {
    interface Resid { double[][] of(double[] par); }

    double[] par;
    double[] se;
    double[][] res;
    double[][] cov;
    double logLik;
    boolean converged;
    int steps;

    /** Minus the log likelihood, +infinity where the residuals explode. */
    static double obj(double[][] r) {
        if (r == null) return Double.POSITIVE_INFINITY;
        int n = r.length, k = r[0].length;
        for (double[] x : r) for (double v : x) if (!(Math.abs(v) < 1e100)) return Double.POSITIVE_INFINITY;
        double ld = La.logdet(La.scale(La.cross(r, r), 1.0 / n));
        return n / 2.0 * (ld + k * Math.log(2 * Math.PI) + k);
    }

    static Gls fit(Resid f, double[] start) { return fit(f, start, true); }

    static Gls fit(Resid f, double[] start, boolean errors) {
        int m = start.length;
        Gls g = new Gls();
        double[] th = start.clone();
        double[][] r = f.of(th);
        double v = obj(r);
        if (Double.isInfinite(v)) {                               // pull the starting values towards zero until the residuals are finite
            for (int i = 0; i < 12 && Double.isInfinite(v); i++) { for (int j = 0; j < m; j++) th[j] *= 0.7; r = f.of(th); v = obj(r); }
            if (Double.isInfinite(v)) throw new IllegalArgumentException("NJTS: the likelihood cannot be computed at the starting values. Difference or rescale the series, or use a smaller model.");
        }
        double lam = 1e-4;
        double[][] info = null;
        double[] scale = new double[m];
        for (int it = 0; it < 300 && m > 0; it++) {
            g.steps = it + 1;
            int n = r.length, k = r[0].length;
            double[][] w = La.lowerInv(La.cholOrFail(La.scale(La.cross(r, r), 1.0 / n), "covariance matrix of the residuals"));
            double[] wr = whiten(w, r);
            double[][] d = new double[m][];
            double[] th0 = th.clone();
            double[] sc = scale;
            IntStream.range(0, m).parallel().forEach(j -> {
                double h = sc[j] > 0 ? 1e-4 * sc[j] : 1e-6 * Math.max(Math.abs(th0[j]), 1e-2);
                double[][] up = null, dn = null;
                for (int a = 0; a < 8 && (up == null || dn == null); a++, h /= 10) {
                    double[] x = th0.clone(); x[j] += h; up = finite(f.of(x));
                    x = th0.clone(); x[j] -= h; dn = finite(f.of(x));
                }
                h *= 10;
                if (up == null || dn == null) { d[j] = new double[wr.length]; return; }
                double[] u = whiten(w, up), l = whiten(w, dn);
                for (int i = 0; i < u.length; i++) u[i] = (u[i] - l[i]) / (2 * h);
                d[j] = u;
            });
            double[][] a = new double[m][m];
            double[] gr = new double[m];
            IntStream.range(0, m).parallel().forEach(i -> { for (int j = 0; j <= i; j++) a[i][j] = La.dot(d[i], d[j]); gr[i] = La.dot(d[i], wr); });
            for (int i = 0; i < m; i++) { for (int j = 0; j < i; j++) a[j][i] = a[i][j]; if (!(a[i][i] > 0)) a[i][i] = 1e-12; }
            info = a;
            for (int j = 0; j < m; j++) scale[j] = 1 / Math.sqrt(a[j][j]);
            boolean moved = false;
            double dec = 0, old = v;
            for (int tr = 0; tr < 40; tr++) {
                double[][] b = La.copy(a);
                for (int i = 0; i < m; i++) b[i][i] *= 1 + lam;
                double[] st = La.mul(La.invSpd(b), gr);
                dec = La.dot(st, gr);
                double[] x = new double[m];
                for (int i = 0; i < m; i++) x[i] = th[i] - st[i];
                double[][] rx = f.of(x);
                double vx = obj(rx);
                if (vx <= v) { th = x; r = rx; moved = vx < v; v = vx; lam = Math.max(lam / 10, 1e-12); break; }
                if (dec < 1e-9) break;
                lam = Math.max(lam * 6, 1e-8);
            }
            if (Math.abs(dec) < 1e-9 || !moved || old - v < 1e-10) { g.converged = Math.abs(dec) < 1e-3; break; }
        }
        g.par = th; g.res = r; g.logLik = -v;
        if (errors && m > 0) {
            double[][] gn = La.invOrNull(info), h = null;
            double[] step = new double[m];
            for (int i = 0; i < m; i++) step[i] = 0.03 * scale[i];
            h = Opt.hessian(x -> obj(f.of(x)), th, step);
            g.cov = Opt.covariance(h, gn);
            g.se = new double[m];
            if (gn != null && g.cov != gn) for (int i = 0; i < m; i++) if (!(g.cov[i][i] > gn[i][i] / 900 && g.cov[i][i] < gn[i][i] * 900)) { g.cov = gn; break; }     // second derivatives lost to rounding
            for (int i = 0; i < m; i++) g.se[i] = Math.sqrt(g.cov[i][i]);
        }
        return g;
    }

    private static double[][] finite(double[][] r) {
        if (r == null) return null;
        for (double[] x : r) for (double v : x) if (!(Math.abs(v) < 1e100)) return null;
        return r;
    }

    private static double[] whiten(double[][] w, double[][] r) {
        int n = r.length, k = w.length;
        double[] o = new double[n * k];
        for (int t = 0; t < n; t++) for (int i = 0; i < k; i++) { double s = 0; for (int j = 0; j <= i; j++) s += w[i][j] * r[t][j]; o[t * k + i] = s; }
        return o;
    }
}
