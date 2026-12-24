package njava.njts;

import java.util.*;

/**
 * Where each coefficient of a VARMA-type model sits. Coefficients form a matrix with one column per equation and rows
 * for the constant, the same-period terms (structural models), the AR terms and the MA terms.
 */
final class Layout {
    final int k, p, q, sp, sq, s;
    final boolean constant, lead, swap;
    final int rowLead, rowAr, rowSar, rowMa, rowSma, rows;
    final int[] arLags, maLags;
    final int maxLag;
    boolean[][] free;
    double[][] leadFix;             // ones and zeros of the same-period matrix that are not estimated
    double[][] value;               // values of the coefficients that are not free (zero)

    Layout(int k, boolean constant, boolean lead, int p, int q) { this(k, constant, lead, p, 0, q, 0, 1, false); }

    Layout(int k, boolean constant, boolean lead, int p, int sp, int q, int sq, int s, boolean swap) {
        this.k = k; this.constant = constant; this.lead = lead; this.p = p; this.q = q; this.sp = sp; this.sq = sq; this.s = s; this.swap = swap;
        int r = constant ? 1 : 0;
        rowLead = r; if (lead) r += k;
        rowAr = r; r += k * p;
        rowSar = r; r += k * sp;
        rowMa = r; r += k * q;
        rowSma = r; r += k * sq;
        rows = r;
        arLags = lags(p, sp); maLags = lags(q, sq);
        int m = 0;
        for (int l : arLags) m = Math.max(m, l);
        for (int l : maLags) m = Math.max(m, l);
        maxLag = m;
        free = new boolean[rows][k];
        for (boolean[] f : free) Arrays.fill(f, true);
        if (lead) { leadFix = La.eye(k); for (int i = 0; i < k; i++) Arrays.fill(free[rowLead + i], false); }
    }

    private int[] lags(int a, int b) {
        List<Integer> l = new ArrayList<>();
        for (int i = 1; i <= a; i++) l.add(i);
        for (int j = 1; j <= b; j++) { l.add(j * s); for (int i = 1; i <= a; i++) l.add(j * s + i); }
        return l.stream().mapToInt(Integer::intValue).toArray();
    }

    int count() { int n = 0; for (boolean[] f : free) for (boolean b : f) if (b) n++; return n; }

    double[] pack(double[][] c) {
        double[] v = new double[count()];
        int n = 0;
        for (int j = 0; j < k; j++) for (int i = 0; i < rows; i++) if (free[i][j]) v[n++] = c[i][j];
        return v;
    }

    double[][] unpack(double[] v) {
        double[][] c = new double[rows][k];
        int n = 0;
        for (int j = 0; j < k; j++) for (int i = 0; i < rows; i++) if (free[i][j]) c[i][j] = v[n++];
        return c;
    }

    /** The reduced form z(t) = c + sum ar z(t-l) + a(t) - sum ma a(t-l) at the lags arLags and maLags. */
    static final class Red { double[] c; double[][][] ar, ma; }

    double[][] leadMatrix(double[][] c) {
        if (!lead) return null;
        double[][] a = La.copy(leadFix);
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) if (free[rowLead + j][i]) a[i][j] = c[rowLead + j][i];
        return a;
    }

    /** Block l (from 0) of the rows that start at row, as a matrix with equations in rows. */
    double[][] block(double[][] c, int row, int l) {
        double[][] b = new double[k][k];
        for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) b[i][j] = c[row + l * k + j][i];
        return b;
    }

    Red reduce(double[][] c) {
        Red r = new Red();
        double[][] inv = null;
        if (lead) { inv = La.invOrNull(leadMatrix(c)); if (inv == null) return null; }
        r.c = constant ? c[0].clone() : new double[k];
        r.ar = expand(c, rowAr, p, rowSar, sp);
        r.ma = expand(c, rowMa, q, rowSma, sq);
        if (inv != null) {
            r.c = La.mul(inv, r.c);
            for (int l = 0; l < r.ar.length; l++) r.ar[l] = La.mul(inv, r.ar[l]);
            for (int l = 0; l < r.ma.length; l++) r.ma[l] = La.mul(inv, r.ma[l]);
        }
        return r;
    }

    private double[][][] expand(double[][] c, int row, int a, int srow, int b) {
        double[][][] o = new double[a + b * (1 + a)][][];
        for (int i = 0; i < a; i++) o[i] = block(c, row, i);
        int n = a;
        for (int j = 0; j < b; j++) {
            double[][] sb = block(c, srow, j);
            o[n++] = sb;
            for (int i = 0; i < a; i++) o[n++] = La.scale(swap ? La.mul(sb, o[i]) : La.mul(o[i], sb), -1);
        }
        return o;
    }

    /** The lags filled in: entry l - 1 is the coefficient matrix at lag l. */
    static double[][][] dense(double[][][] a, int[] lags, int k) {
        int m = 0;
        for (int l : lags) m = Math.max(m, l);
        double[][][] d = new double[m][k][k];
        for (int i = 0; i < lags.length; i++) d[lags[i] - 1] = La.add(d[lags[i] - 1], a[i]);
        return d;
    }

    /** Residuals from row first on; pre holds residuals of the first rows when they are given. Null when they explode. */
    double[][] residuals(double[][] z, double[][] c, int first, double[][] pre) {
        Red r = reduce(c);
        if (r == null) return null;
        int n = z.length;
        double[][] a = new double[n][k];
        for (int t = 0; t < n; t++) {
            if (pre != null && t < pre.length) { a[t] = pre[t].clone(); continue; }
            double[] at = a[t], zt = z[t];
            for (int i = 0; i < k; i++) at[i] = zt[i] - r.c[i];
            for (int l = 0; l < arLags.length; l++) if (t >= arLags[l]) sub(at, r.ar[l], z[t - arLags[l]], -1);
            for (int l = 0; l < maLags.length; l++) if (t >= maLags[l]) sub(at, r.ma[l], a[t - maLags[l]], 1);
            for (double v : at) if (!(Math.abs(v) < 1e60)) return null;
        }
        return first == 0 ? a : Arrays.copyOfRange(a, first, n);
    }

    private static void sub(double[] at, double[][] m, double[] v, int sign) {
        for (int i = 0; i < at.length; i++) { double s = 0; double[] mi = m[i]; for (int j = 0; j < v.length; j++) s += mi[j] * v[j]; at[i] += sign * s; }
    }

    String[] terms(String[] names) {
        String[] t = new String[rows];
        if (constant) t[0] = "CONST";
        if (lead) for (int j = 0; j < k; j++) t[rowLead + j] = names[j] + "(t)";
        for (int l = 0; l < p; l++) for (int j = 0; j < k; j++) t[rowAr + l * k + j] = names[j] + "(t-" + (l + 1) + ")";
        for (int l = 0; l < sp; l++) for (int j = 0; j < k; j++) t[rowSar + l * k + j] = names[j] + "(t-" + (l + 1) * s + ")";
        for (int l = 0; l < q; l++) for (int j = 0; j < k; j++) t[rowMa + l * k + j] = "a." + names[j] + "(t-" + (l + 1) + ")";
        for (int l = 0; l < sq; l++) for (int j = 0; j < k; j++) t[rowSma + l * k + j] = "a." + names[j] + "(t-" + (l + 1) * s + ")";
        return t;
    }
}
