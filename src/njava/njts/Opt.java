package njava.njts;

import java.util.function.ToDoubleFunction;
import java.util.stream.IntStream;

/** Minimisation by BFGS with numerical derivatives; box bounds are handled by a change of variable. */
final class Opt {
    double[] x;
    double value;
    double[][] cov;
    double[] se;
    int steps;
    boolean converged;

    /** Minimises f. lo and hi may hold infinities; f may return +infinity where the parameters make no sense. */
    static Opt min(ToDoubleFunction<double[]> f, double[] start, double[] lo, double[] hi) {
        int n = start.length;
        double[] sc = new double[n];
        for (int i = 0; i < n; i++) sc[i] = lo[i] == Double.NEGATIVE_INFINITY || hi[i] == Double.POSITIVE_INFINITY ? Math.max(Math.abs(start[i]), 1e-3) : 1;
        ToDoubleFunction<double[]> g = u -> { double v = f.applyAsDouble(back(u, lo, hi, sc)); return Double.isNaN(v) ? Double.POSITIVE_INFINITY : v; };
        double[] u = new double[n];
        for (int i = 0; i < n; i++) u[i] = fwd(start[i], lo[i], hi[i], sc[i]);
        Opt o = new Opt();
        double v = g.applyAsDouble(u);
        if (Double.isInfinite(v)) throw new IllegalArgumentException("NJTS: the likelihood cannot be computed at the starting values. Check the data for outliers or constant series.");
        int resets = 0;
        double[][] h = La.eye(n);
        double[] gr = grad(g, u);
        for (int it = 0; it < 500; it++) {
            o.steps = it + 1;
            double[] d = La.mul(h, gr);
            double slope = -La.dot(d, gr);
            if (!(slope < 0)) { h = La.eye(n); d = gr.clone(); slope = -La.dot(gr, gr); }
            double big = 0;
            for (double z : d) big = Math.max(big, Math.abs(z));
            double st = big > 2 ? 2 / big : 1, nv = v;
            double[] nu = u;
            boolean ok = false;
            for (int tr = 0; tr < 40; tr++, st /= 2.5) {
                nu = u.clone();
                for (int i = 0; i < n; i++) nu[i] -= st * d[i];
                nv = g.applyAsDouble(nu);
                if (nv <= v + 1e-4 * st * slope) { ok = true; break; }
            }
            double gain = v - nv;
            if (!ok || gain < 1e-9 * (1 + Math.abs(v)) * 1e-2) {
                if (ok) { u = nu; v = nv; gr = grad(g, u); }
                if (resets++ >= 2) { o.converged = true; break; }
                h = La.eye(n);
                double mx = 0;
                for (double z : gr) mx = Math.max(mx, Math.abs(z));
                if (mx < 1e-6) { o.converged = true; break; }
                for (int i = 0; i < n; i++) h[i][i] = 1 / Math.max(1, mx);
                continue;
            }
            double[] ng = grad(g, nu), s = new double[n], y = new double[n];
            for (int i = 0; i < n; i++) { s[i] = nu[i] - u[i]; y[i] = ng[i] - gr[i]; }
            double sy = La.dot(s, y);
            if (sy > 1e-12) {
                if (it == 0) { double c = sy / La.dot(y, y); for (int i = 0; i < n; i++) h[i][i] = c; }
                double[] hy = La.mul(h, y);
                double yhy = La.dot(y, hy);
                for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) h[i][j] += (1 + yhy / sy) * s[i] * s[j] / sy - (hy[i] * s[j] + s[i] * hy[j]) / sy;
            }
            u = nu; v = nv; gr = ng;
        }
        o.x = back(u, lo, hi, sc);
        o.value = v;
        double[] step = new double[n];
        for (int i = 0; i < n; i++) {                              // a step that moves the likelihood by about 0.001, kept inside the bounds
            double room = Math.min(o.x[i] - lo[i], hi[i] - o.x[i]) / 2.01, s = 1e-4 * Math.max(Math.abs(o.x[i]), 1e-3);
            for (int a = 0; a < 40; a++) {
                double[] p = o.x.clone(), q = o.x.clone();
                p[i] += s; q[i] -= s;
                double c = f.applyAsDouble(p) + f.applyAsDouble(q) - 2 * v;
                if (c > 4e-3) s /= 1.7; else if (c < 4e-4 && s < room / 2 && s < Math.max(Math.abs(o.x[i]), 0.1) / 4) s *= 1.7; else break;
            }
            step[i] = Math.min(s, room);
        }
        o.cov = covariance(hessian(f, o.x, step), null);
        o.se = new double[n];
        for (int i = 0; i < n; i++) o.se[i] = Math.sqrt(o.cov[i][i]);
        return o;
    }

    static double[] fill(int n, double v) { double[] a = new double[n]; java.util.Arrays.fill(a, v); return a; }

    private static double fwd(double x, double lo, double hi, double sc) {
        boolean a = lo > Double.NEGATIVE_INFINITY, b = hi < Double.POSITIVE_INFINITY;
        if (a && b) { double p = Math.min(1 - 1e-6, Math.max(1e-6, (x - lo) / (hi - lo))); return Math.log(p / (1 - p)); }
        if (a) return Math.log(Math.max(x - lo, 1e-12) / sc);
        return x / sc;
    }

    private static double[] back(double[] u, double[] lo, double[] hi, double[] sc) {
        double[] x = new double[u.length];
        for (int i = 0; i < x.length; i++) {
            boolean a = lo[i] > Double.NEGATIVE_INFINITY, b = hi[i] < Double.POSITIVE_INFINITY;
            x[i] = a && b ? lo[i] + (hi[i] - lo[i]) / (1 + Math.exp(-u[i])) : a ? lo[i] + sc[i] * Math.exp(u[i]) : u[i] * sc[i];
        }
        return x;
    }

    private static double[] grad(ToDoubleFunction<double[]> g, double[] u) {
        double[] r = new double[u.length];
        IntStream.range(0, u.length).parallel().forEach(i -> {
            double h = 1e-5 * Math.max(1, Math.abs(u[i]));
            double[] a = u.clone(), b = u.clone();
            a[i] += h; b[i] -= h;
            double x = g.applyAsDouble(a), y = g.applyAsDouble(b);
            if (Double.isInfinite(x) || Double.isInfinite(y)) {
                double c = g.applyAsDouble(u);
                r[i] = Double.isInfinite(x) ? (Double.isInfinite(y) ? 0 : (c - y) / h) : (x - c) / h;
            } else r[i] = (x - y) / (2 * h);
        });
        return r;
    }

    /** Second derivatives by central differences. */
    static double[][] hessian(ToDoubleFunction<double[]> f, double[] x, double[] h) {
        int n = x.length;
        double[][] r = new double[n][n];
        double v = f.applyAsDouble(x);
        IntStream.range(0, n * (n + 1) / 2).parallel().forEach(c -> {
            int i = 0, j = c;
            while (j > i) { i++; j -= i; }
            if (i == j) { r[i][i] = (at(f, x, h, i, 1, i, 0) - 2 * v + at(f, x, h, i, -1, i, 0)) / (h[i] * h[i]); return; }
            r[i][j] = (at(f, x, h, i, 1, j, 1) - at(f, x, h, i, 1, j, -1) - at(f, x, h, i, -1, j, 1) + at(f, x, h, i, -1, j, -1)) / (4 * h[i] * h[j]);
            r[j][i] = r[i][j];
        });
        return r;
    }

    private static double at(ToDoubleFunction<double[]> f, double[] x, double[] h, int i, int a, int j, int b) {
        double[] y = x.clone();
        y[i] += a * h[i]; y[j] += b * h[j];
        return f.applyAsDouble(y);
    }

    /** Inverse of the Hessian where it is positive definite, otherwise the fallback, otherwise NaN on the diagonal. */
    static double[][] covariance(double[][] h, double[][] fallback) {
        int n = h.length;
        double[][] s = new double[n][n];
        boolean ok = true;
        for (int i = 0; i < n; i++) ok &= h[i][i] > 0 && !Double.isInfinite(h[i][i]);
        if (ok) {
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { s[i][j] = h[i][j] / Math.sqrt(h[i][i] * h[j][j]); if (Double.isNaN(s[i][j])) ok = false; }
            if (ok && La.chol(s) != null) return La.invSpd(h);
        }
        if (fallback != null) return fallback;
        double[][] na = new double[n][n];
        for (int i = 0; i < n; i++) na[i][i] = Double.NaN;
        return na;
    }
}
