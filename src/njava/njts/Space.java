package njava.njts;

/** Exact Gaussian likelihood of a stationary VARMA model by the Kalman filter (Harvey's state-space form). */
final class Space {
    private Space() {}

    /** Log likelihood of rows z (mean already removed); innov, when given, receives the standardised or plain innovations. */
    static double logLik(double[][] z, double[][][] ar, double[][][] ma, double[][] sigma, double[][] innov, boolean unit) {
        int k = z[0].length, r = Math.max(ar.length, ma.length + 1), m = k * r, n = z.length;
        if (ar.length > 0 && spectral(ar) >= 0.99999) return Double.NEGATIVE_INFINITY;
        double[][] big = new double[m][k];
        for (int i = 0; i < k; i++) big[i][i] = 1;
        for (int l = 0; l < ma.length; l++) for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) big[(l + 1) * k + i][j] = -ma[l][i][j];
        double[][] q = La.mul(La.mul(big, sigma), La.t(big)), p = stationary(ar, q, k, r);
        if (p == null) return Double.NEGATIVE_INFINITY;
        double[] a = new double[m];
        double ll = 0, ld = 0;
        double[][] li = null, kg = null;
        boolean steady = false;
        for (int t = 0; t < n; t++) {
            if (!steady) {
                double[][] f = new double[k][k];
                for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) f[i][j] = (p[i][j] + p[j][i]) / 2;
                double[][] l = La.chol(f);
                if (l == null) return Double.NEGATIVE_INFINITY;
                li = La.lowerInv(l);
                ld = 0;
                for (int i = 0; i < k; i++) ld += 2 * Math.log(l[i][i]);
                double[][] fi = La.cross(li, li), tp = left(ar, La.cols(p, 0, k), k, r);
                kg = La.mul(tp, fi);
                double[][] np = left(ar, La.t(left(ar, p, k, r)), k, r);
                double gap = 0;
                for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) {
                    double s = np[i][j] + q[i][j];
                    for (int c = 0; c < k; c++) s -= kg[i][c] * tp[j][c];
                    np[i][j] = s;
                    gap = Math.max(gap, Math.abs(s - p[i][j]) / Math.sqrt(q[i % k][i % k] * q[j % k][j % k] + 1e-300));
                }
                p = np;
                steady = gap < 1e-13;
            }
            double[] v = new double[k];
            for (int i = 0; i < k; i++) v[i] = z[t][i] - a[i];
            double s = 0;
            double[] w = new double[k];
            for (int i = 0; i < k; i++) { for (int j = 0; j <= i; j++) w[i] += li[i][j] * v[j]; s += w[i] * w[i]; }
            if (innov != null) innov[t] = unit ? w : v;
            ll -= 0.5 * (k * Math.log(2 * Math.PI) + ld + s);
            double[] na = new double[m];
            for (int l = 0; l < r; l++) for (int i = 0; i < k; i++) {
                double x = l + 1 < r ? a[(l + 1) * k + i] : 0;
                if (l < ar.length) for (int j = 0; j < k; j++) x += ar[l][i][j] * a[j];
                for (int j = 0; j < k; j++) x += kg[l * k + i][j] * v[j];
                na[l * k + i] = x;
            }
            a = na;
        }
        return Double.isNaN(ll) ? Double.NEGATIVE_INFINITY : ll;
    }

    /** T m for the transition matrix T. */
    private static double[][] left(double[][][] ar, double[][] m, int k, int r) {
        int c = m[0].length;
        double[][] o = new double[k * r][c];
        for (int l = 0; l < r; l++) for (int i = 0; i < k; i++) {
            double[] row = o[l * k + i];
            if (l + 1 < r) System.arraycopy(m[(l + 1) * k + i], 0, row, 0, c);
            if (l < ar.length) for (int j = 0; j < k; j++) { double v = ar[l][i][j]; if (v != 0) for (int x = 0; x < c; x++) row[x] += v * m[j][x]; }
        }
        return o;
    }

    /** Solves P = T P T' + Q by doubling. */
    private static double[][] stationary(double[][][] ar, double[][] q, int k, int r) {
        double[][] p = La.copy(q), a = left(ar, La.eye(k * r), k, r);
        for (int it = 0; it < 60; it++) {
            double[][] d = La.mul(La.mul(a, p), La.t(a));
            double g = 0, s = 0;
            for (int i = 0; i < d.length; i++) for (int j = 0; j < d.length; j++) { g = Math.max(g, Math.abs(d[i][j])); s = Math.max(s, Math.abs(p[i][j])); p[i][j] += d[i][j]; }
            if (!(s < 1e200)) return null;
            if (g <= 1e-15 * s) return p;
            a = La.mul(a, a);
        }
        return null;
    }

    static double spectral(double[][][] a) { return a.length == 0 ? 0 : La.moduli(La.companion(a))[0]; }
}
