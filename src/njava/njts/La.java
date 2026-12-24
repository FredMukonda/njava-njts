package njava.njts;

import org.ejml.data.Complex_F64;
import org.ejml.simple.SimpleMatrix;
import org.ejml.simple.SimpleSVD;

/** Small dense linear algebra on double[row][column], used inside the package. */
final class La {
    private La() {}

    static double[][] eye(int n) { double[][] a = new double[n][n]; for (int i = 0; i < n; i++) a[i][i] = 1; return a; }

    static double[][] diag(double[] d) { double[][] a = new double[d.length][d.length]; for (int i = 0; i < d.length; i++) a[i][i] = d[i]; return a; }

    static double[] diagOf(double[][] a) { double[] d = new double[a.length]; for (int i = 0; i < d.length; i++) d[i] = a[i][i]; return d; }

    static double[][] copy(double[][] a) { double[][] b = new double[a.length][]; for (int i = 0; i < b.length; i++) b[i] = a[i].clone(); return b; }

    static double[][] t(double[][] a) {
        if (a.length == 0) return new double[0][0];
        double[][] b = new double[a[0].length][a.length];
        for (int i = 0; i < a.length; i++) for (int j = 0; j < b.length; j++) b[j][i] = a[i][j];
        return b;
    }

    static double[][] mul(double[][] a, double[][] b) {
        int n = a.length, m = b.length, c = m == 0 ? 0 : b[0].length;
        double[][] r = new double[n][c];
        for (int i = 0; i < n; i++) for (int l = 0; l < m; l++) {
            double v = a[i][l];
            if (v == 0) continue;
            double[] bl = b[l], ri = r[i];
            for (int j = 0; j < c; j++) ri[j] += v * bl[j];
        }
        return r;
    }

    static double[][] mul(double[][] a, double[][] b, double[][] c) { return mul(mul(a, b), c); }

    static double[] mul(double[][] a, double[] x) {
        double[] y = new double[a.length];
        for (int i = 0; i < y.length; i++) { double s = 0; for (int j = 0; j < x.length; j++) s += a[i][j] * x[j]; y[i] = s; }
        return y;
    }

    /** a'b */
    static double[][] cross(double[][] a, double[][] b) {
        int n = a.length, p = n == 0 ? 0 : a[0].length, q = n == 0 ? 0 : b[0].length;
        double[][] r = new double[p][q];
        for (int t = 0; t < n; t++) for (int i = 0; i < p; i++) { double v = a[t][i]; if (v != 0) for (int j = 0; j < q; j++) r[i][j] += v * b[t][j]; }
        return r;
    }

    static double[][] add(double[][] a, double[][] b) { return lin(1, a, 1, b); }
    static double[][] sub(double[][] a, double[][] b) { return lin(1, a, -1, b); }

    static double[][] lin(double u, double[][] a, double v, double[][] b) {
        double[][] r = new double[a.length][];
        for (int i = 0; i < r.length; i++) { r[i] = new double[a[i].length]; for (int j = 0; j < r[i].length; j++) r[i][j] = u * a[i][j] + v * b[i][j]; }
        return r;
    }

    static double[][] scale(double[][] a, double c) {
        double[][] r = copy(a);
        for (double[] x : r) for (int j = 0; j < x.length; j++) x[j] *= c;
        return r;
    }

    static double trace(double[][] a) { double s = 0; for (int i = 0; i < a.length; i++) s += a[i][i]; return s; }
    static double dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

    /** Columns from..to-1. */
    static double[][] cols(double[][] a, int from, int to) {
        double[][] r = new double[a.length][];
        for (int i = 0; i < r.length; i++) r[i] = java.util.Arrays.copyOfRange(a[i], from, to);
        return r;
    }

    static double[][] rows(double[][] a, int from, int to) { return copy(java.util.Arrays.copyOfRange(a, from, to)); }

    static double[] col(double[][] a, int j) { double[] c = new double[a.length]; for (int i = 0; i < c.length; i++) c[i] = a[i][j]; return c; }

    static double[][] cbind(double[][]... ms) {
        int n = 0, w = 0;
        for (double[][] m : ms) if (m != null && m.length > 0) { n = m.length; w += m[0].length; }
        double[][] r = new double[n][w];
        int at = 0;
        for (double[][] m : ms) if (m != null && m.length > 0) { for (int i = 0; i < n; i++) System.arraycopy(m[i], 0, r[i], at, m[i].length); at += m[0].length; }
        return r;
    }

    static double[][] rbind(double[][] a, double[][] b) {
        double[][] r = new double[a.length + b.length][];
        for (int i = 0; i < a.length; i++) r[i] = a[i].clone();
        for (int i = 0; i < b.length; i++) r[a.length + i] = b[i].clone();
        return r;
    }

    /** Lower Cholesky factor, or null when the matrix is not positive definite. */
    static double[][] chol(double[][] a) {
        int n = a.length;
        double[][] l = new double[n][n];
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double s = a[i][j];
            for (int m = 0; m < j; m++) s -= l[i][m] * l[j][m];
            if (i == j) { if (!(s > 0) || Double.isInfinite(s)) return null; l[i][i] = Math.sqrt(s); }
            else l[i][j] = s / l[j][j];
        }
        return l;
    }

    static double[][] cholOrFail(double[][] a, String what) {
        double[][] l = chol(a);
        if (l == null) throw new IllegalArgumentException("NJTS: the " + what + " is not positive definite. Look for series that are constant or that are sums of the others.");
        return l;
    }

    /** log determinant of a positive definite matrix; +infinity when it is not. */
    static double logdet(double[][] a) {
        double[][] l = chol(a);
        if (l == null) return Double.POSITIVE_INFINITY;
        double s = 0;
        for (int i = 0; i < l.length; i++) s += Math.log(l[i][i]);
        return 2 * s;
    }

    /** Solves l x = b for a lower triangular l. */
    static double[] fsolve(double[][] l, double[] b) {
        double[] x = b.clone();
        for (int i = 0; i < x.length; i++) { for (int j = 0; j < i; j++) x[i] -= l[i][j] * x[j]; x[i] /= l[i][i]; }
        return x;
    }

    static double[][] lowerInv(double[][] l) {
        int n = l.length;
        double[][] r = new double[n][n];
        for (int c = 0; c < n; c++) { double[] e = new double[n]; e[c] = 1; e = fsolve(l, e); for (int i = 0; i < n; i++) r[i][c] = e[i]; }
        return r;
    }

    /** Inverse by Gauss-Jordan with pivoting; null when singular. */
    static double[][] invOrNull(double[][] a) {
        int n = a.length;
        double[][] m = new double[n][2 * n];
        double[] big = new double[n];
        for (int i = 0; i < n; i++) { System.arraycopy(a[i], 0, m[i], 0, n); m[i][n + i] = 1; for (int j = 0; j < n; j++) big[i] = Math.max(big[i], Math.abs(a[i][j])); }
        for (int c = 0; c < n; c++) {
            int p = c;
            for (int i = c + 1; i < n; i++) if (Math.abs(m[i][c]) > Math.abs(m[p][c])) p = i;
            double pv = m[p][c];
            if (!(Math.abs(pv) > 1e-300)) return null;
            double[] tmp = m[p]; m[p] = m[c]; m[c] = tmp;
            for (int j = c; j < 2 * n; j++) m[c][j] /= pv;
            for (int i = 0; i < n; i++) if (i != c && m[i][c] != 0) { double f = m[i][c]; for (int j = c; j < 2 * n; j++) m[i][j] -= f * m[c][j]; }
        }
        return cols(m, n, 2 * n);
    }

    static double[][] inv(double[][] a) {
        double[][] r = invOrNull(a);
        if (r == null) throw new IllegalArgumentException("NJTS: a matrix has no inverse. Look for series that are constant or that repeat each other.");
        return r;
    }

    /** Inverse of a symmetric positive definite matrix, scaled first so that units of measurement do not matter. */
    static double[][] invSpd(double[][] a) {
        int n = a.length;
        double[] d = new double[n];
        for (int i = 0; i < n; i++) d[i] = a[i][i] > 0 ? 1 / Math.sqrt(a[i][i]) : 1;
        double[][] s = new double[n][n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) s[i][j] = a[i][j] * d[i] * d[j];
        double[][] l = chol(s), r;
        if (l != null) { double[][] li = lowerInv(l); r = cross(li, li); }
        else r = inv(s);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) r[i][j] *= d[i] * d[j];
        return r;
    }

    /** Symmetric eigenproblem: values in decreasing order; vectors in columns, the largest entry of each positive. */
    record Eig(double[] values, double[][] vectors) {}

    static Eig symEig(double[][] a0) {
        int n = a0.length;
        double[][] a = copy(a0), v = eye(n);
        for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) a[i][j] = a[j][i] = (a0[i][j] + a0[j][i]) / 2;
        for (int sweep = 0; sweep < 100; sweep++) {
            double off = 0, all = 0;
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { all += a[i][j] * a[i][j]; if (i != j) off += a[i][j] * a[i][j]; }
            if (off <= 1e-30 * all) break;
            for (int p = 0; p < n - 1; p++) for (int q = p + 1; q < n; q++) {
                if (a[p][q] == 0) continue;
                double th = (a[q][q] - a[p][p]) / (2 * a[p][q]);
                double tt = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(tt * tt + 1), s = tt * c;
                for (int i = 0; i < n; i++) { double x = a[i][p], y = a[i][q]; a[i][p] = c * x - s * y; a[i][q] = s * x + c * y; }
                double[] ap = a[p], aq = a[q];
                for (int i = 0; i < n; i++) { double x = ap[i], y = aq[i]; ap[i] = c * x - s * y; aq[i] = s * x + c * y; }
                for (int i = 0; i < n; i++) { double x = v[i][p], y = v[i][q]; v[i][p] = c * x - s * y; v[i][q] = s * x + c * y; }
            }
        }
        Integer[] o = new Integer[n];
        for (int i = 0; i < n; i++) o[i] = i;
        java.util.Arrays.sort(o, (x, y) -> Double.compare(a[y][y], a[x][x]));
        double[] w = new double[n];
        double[][] u = new double[n][n];
        for (int j = 0; j < n; j++) {
            w[j] = a[o[j]][o[j]];
            int b = 0;
            for (int i = 0; i < n; i++) if (Math.abs(v[i][o[j]]) > Math.abs(v[b][o[j]]) + 1e-12) b = i;
            double sg = v[b][o[j]] < 0 ? -1 : 1;
            for (int i = 0; i < n; i++) u[i][j] = sg * v[i][o[j]];
        }
        return new Eig(w, u);
    }

    /** Symmetric power: a^pow by eigenvalues (0.5: square root, -0.5: inverse square root). */
    static double[][] symPow(double[][] a, double pow) {
        Eig e = symEig(a);
        int n = a.length;
        double[][] r = new double[n][n];
        for (int m = 0; m < n; m++) {
            if (!(e.values[m] > 0)) throw new IllegalArgumentException("NJTS: a covariance matrix is not positive definite. Look for series that are constant or that are sums of the others.");
            double w = Math.pow(e.values[m], pow);
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) r[i][j] += w * e.vectors[i][m] * e.vectors[j][m];
        }
        return r;
    }

    /** Moduli of the eigenvalues of a general matrix, largest first. */
    static double[] moduli(double[][] a) {
        int n = a.length;
        double[] m = new double[n];
        if (n == 0) return m;
        int i = 0;
        for (Complex_F64 z : new SimpleMatrix(a).eig().getEigenvalues()) m[i++] = z.getMagnitude();
        java.util.Arrays.sort(m);
        for (int l = 0, r = n - 1; l < r; l++, r--) { double x = m[l]; m[l] = m[r]; m[r] = x; }
        return m;
    }

    /** Companion matrix of z(t) = a[0] z(t-1) + a[1] z(t-2) + ... */
    static double[][] companion(double[][][] a) {
        int p = a.length;
        if (p == 0) return new double[0][0];
        int k = a[0].length;
        double[][] c = new double[k * p][k * p];
        for (int l = 0; l < p; l++) for (int i = 0; i < k; i++) System.arraycopy(a[l][i], 0, c[i], l * k, k);
        for (int i = k; i < k * p; i++) c[i][i - k] = 1;
        return c;
    }

    /** Splits a k x (k m) matrix into m blocks. */
    static double[][][] blocks(double[][] a, int k) {
        if (a == null || a.length == 0 || a[0].length == 0) return new double[0][][];
        int m = a[0].length / k;
        double[][][] b = new double[m][][];
        for (int l = 0; l < m; l++) b[l] = cols(a, l * k, (l + 1) * k);
        return b;
    }

    static double[][] join(double[][][] b) { return b.length == 0 ? null : cbind(b); }

    static double[] means(double[][] x) {
        double[] m = new double[x[0].length];
        for (double[] r : x) for (int j = 0; j < m.length; j++) m[j] += r[j];
        for (int j = 0; j < m.length; j++) m[j] /= x.length;
        return m;
    }

    static double[][] center(double[][] x) {
        double[] m = means(x);
        double[][] r = copy(x);
        for (double[] v : r) for (int j = 0; j < m.length; j++) v[j] -= m[j];
        return r;
    }

    /** Sample covariance matrix, divisor n - 1. */
    static double[][] cov(double[][] x) { double[][] c = center(x); return scale(cross(c, c), 1.0 / (x.length - 1)); }

    static double[][] cov2cor(double[][] s) {
        int n = s.length;
        double[][] r = new double[n][n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) r[i][j] = i == j ? 1 : s[i][j] / Math.sqrt(s[i][i] * s[j][j]);
        return r;
    }

    static double[][] cor(double[][] x) { return cov2cor(cov(x)); }

    /** Least squares by Householder QR on scaled columns: coefficients, (X'X)^-1 and residuals. */
    record Ls(double[][] b, double[][] xxi, double[][] res) {}

    static Ls ols(double[][] x, double[][] y) {
        int n = x.length, p = n == 0 ? 0 : x[0].length, k = y[0].length;
        if (n < p) throw new IllegalArgumentException("NJTS: " + n + " observations are too few for " + p + " coefficients in each equation. Use fewer lags or series.");
        double[][] a = copy(x), q = copy(y);
        double[] sc = new double[p];
        for (int j = 0; j < p; j++) {
            for (int i = 0; i < n; i++) sc[j] += a[i][j] * a[i][j];
            sc[j] = Math.sqrt(sc[j]);
            if (sc[j] == 0) throw new IllegalArgumentException("NJTS: a regressor is zero throughout, so its coefficient cannot be estimated.");
            for (int i = 0; i < n; i++) a[i][j] /= sc[j];
        }
        for (int j = 0; j < p; j++) {
            double nr = 0;
            for (int i = j; i < n; i++) nr += a[i][j] * a[i][j];
            nr = Math.sqrt(nr);
            if (nr < 1e-11) throw new IllegalArgumentException("NJTS: the regressors repeat each other (collinear), so the coefficients cannot be told apart. Drop a series or a lag.");
            double al = a[j][j] > 0 ? -nr : nr, v0 = a[j][j] - al, vv = 0;
            double[] v = new double[n];
            v[j] = v0;
            for (int i = j + 1; i < n; i++) v[i] = a[i][j];
            for (int i = j; i < n; i++) vv += v[i] * v[i];
            for (int c = j; c < p; c++) { double s = 0; for (int i = j; i < n; i++) s += v[i] * a[i][c]; s *= 2 / vv; for (int i = j; i < n; i++) a[i][c] -= s * v[i]; }
            for (int c = 0; c < k; c++) { double s = 0; for (int i = j; i < n; i++) s += v[i] * q[i][c]; s *= 2 / vv; for (int i = j; i < n; i++) q[i][c] -= s * v[i]; }
        }
        double[][] b = new double[p][k], ri = new double[p][p];
        for (int c = 0; c < k; c++) for (int i = p - 1; i >= 0; i--) { double s = q[i][c]; for (int j = i + 1; j < p; j++) s -= a[i][j] * b[j][c]; b[i][c] = s / a[i][i]; }
        for (int c = 0; c < p; c++) for (int i = c; i >= 0; i--) { double s = i == c ? 1 : 0; for (int j = i + 1; j <= c; j++) s -= a[i][j] * ri[j][c]; ri[i][c] = s / a[i][i]; }
        double[][] xxi = mul(ri, t(ri));
        for (int i = 0; i < p; i++) { for (int c = 0; c < k; c++) b[i][c] /= sc[i]; for (int j = 0; j < p; j++) xxi[i][j] /= sc[i] * sc[j]; }
        double[][] res = copy(y);
        for (int i = 0; i < n; i++) for (int j = 0; j < p; j++) { double v = x[i][j]; if (v != 0) for (int c = 0; c < k; c++) res[i][c] -= v * b[j][c]; }
        return new Ls(b, xxi, res);
    }

    /** Canonical correlations of x and y (both centred), decreasing, with the coefficients of the variates (unit variance x n). */
    record Can(double[] cor, double[][] xc, double[][] yc) {}

    static Can cancor(double[][] x0, double[][] y0) {
        double[][] x = center(x0), y = center(y0);
        double[][] lx = lowerInv(cholOrFail(cross(x, x), "covariance matrix of the first set of variables"));
        double[][] ly = lowerInv(cholOrFail(cross(y, y), "covariance matrix of the second set of variables"));
        double[][] m = mul(mul(lx, cross(x, y)), t(ly));
        SimpleSVD<SimpleMatrix> s = new SimpleMatrix(m).svd(true);
        int r = Math.min(m.length, m[0].length);
        double[] c = new double[r];
        double[][] u = new double[m.length][r], v = new double[m[0].length][r];
        Integer[] o = new Integer[r];
        for (int i = 0; i < r; i++) o[i] = i;
        java.util.Arrays.sort(o, (i, j) -> Double.compare(s.getW().get(j, j), s.getW().get(i, i)));
        for (int j = 0; j < r; j++) {
            c[j] = Math.min(1, s.getW().get(o[j], o[j]));
            for (int i = 0; i < u.length; i++) u[i][j] = s.getU().get(i, o[j]);
            for (int i = 0; i < v.length; i++) v[i][j] = s.getV().get(i, o[j]);
        }
        return new Can(c, mul(t(lx), u), mul(t(ly), v));
    }

    static double[][] kron(double[][] a, double[][] b) {
        int m = b.length, n = b[0].length;
        double[][] r = new double[a.length * m][a[0].length * n];
        for (int i = 0; i < a.length; i++) for (int j = 0; j < a[0].length; j++) for (int p = 0; p < m; p++) for (int q = 0; q < n; q++) r[i * m + p][j * n + q] = a[i][j] * b[p][q];
        return r;
    }

    /** Autocorrelations 0..lags, as R's acf: divisor n at every lag. */
    static double[] acf(double[] x, int lags) {
        int n = x.length;
        double m = 0;
        for (double v : x) m += v / n;
        double[] r = new double[lags + 1];
        for (int l = 0; l <= lags; l++) for (int t = l; t < n; t++) r[l] += (x[t] - m) * (x[t - l] - m);
        for (int l = lags; l >= 0; l--) r[l] /= r[0];
        return r;
    }

    /** Ranks from 1, ties averaged. */
    static double[] rank(double[] x) {
        Integer[] o = new Integer[x.length];
        for (int i = 0; i < o.length; i++) o[i] = i;
        java.util.Arrays.sort(o, (a, b) -> Double.compare(x[a], x[b]));
        double[] r = new double[x.length];
        for (int i = 0; i < o.length; ) {
            int j = i;
            while (j + 1 < o.length && x[o[j + 1]] == x[o[i]]) j++;
            for (int m = i; m <= j; m++) r[o[m]] = (i + j) / 2.0 + 1;
            i = j + 1;
        }
        return r;
    }

    /** Quantile as in R (type 7). */
    static double quantile(double[] x, double p) {
        double[] s = x.clone();
        java.util.Arrays.sort(s);
        double h = (s.length - 1) * p;
        int i = (int) Math.floor(h);
        return i + 1 < s.length ? s[i] + (h - i) * (s[i + 1] - s[i]) : s[i];
    }

    static double chi2p(double x, double df) {
        if (Double.isNaN(x)) return Double.NaN;
        return x <= 0 ? 1 : org.hipparchus.special.Gamma.regularizedGammaQ(df / 2, x / 2);
    }

    static double normp(double t) { return 2 * new org.hipparchus.distribution.continuous.NormalDistribution(0, 1).cumulativeProbability(-Math.abs(t)); }
    static double qnorm(double p) { return new org.hipparchus.distribution.continuous.NormalDistribution(0, 1).inverseCumulativeProbability(p); }
    static double lgamma(double x) { return org.hipparchus.special.Gamma.logGamma(x); }
}
