package njava.njts;

import java.util.*;
import njava.Out;

/** Transfer function models of one series on one or two inputs, their corner table and their backtest. */
final class Transfer {
    private Transfer() {}

    static MtsTable corner(double[] y, double[] x, int nrow, int ncol) {
        int n = Math.min(y.length, x.length), lag = nrow + ncol;
        Estim.need(n > lag + 5, "the series are too short for this corner table.");
        double[] v = new double[lag + 1], yy = Arrays.copyOfRange(y, lag, n);
        double big = 0;
        for (int i = 0; i <= lag; i++) { v[i] = njava.Stats.cor(yy, Arrays.copyOfRange(x, lag - i, n - i)); big = Math.max(big, Math.abs(v[i])); }
        for (int i = 0; i <= lag; i++) v[i] /= big;
        double[][] t = new double[nrow][ncol];
        double crit = 2 / Math.sqrt(n);
        String[] hd = new String[ncol + 1], rn = new String[nrow], cn = new String[ncol];
        hd[0] = "";
        StringBuilder pic = new StringBuilder();
        for (int j = 1; j <= ncol; j++) cn[j - 1] = "r=" + j;
        for (int i = 0; i < nrow; i++) {
            rn[i] = "lag " + i;
            pic.append(Out.pad(rn[i], 8, false));
            for (int j = 1; j <= ncol; j++) {
                double[][] m = new double[j][j];
                for (int a = 0; a < j; a++) for (int b = 0; b < j; b++) { int ix = i + a - b; m[a][b] = ix >= 0 ? v[ix] : 0; }
                t[i][j - 1] = det(m);
                pic.append(Math.abs(t[i][j - 1]) > crit ? "X " : "O ");
            }
            pic.append(i < nrow - 1 ? "\n" : "");
        }
        return new MtsTable("Corner table of a transfer function").print("Values", rn, cn, t).print("Simplified: X beyond 2/sqrt(T) = " + Out.f(crit, 3), pic.toString()).put("corner", t)
                .read("The delay b is the number of rows of O at the top. A lower right block of O that starts in row b + s + 1 and column r + 1 suggests orders (r, s, b).");
    }

    static double det(double[][] a) {
        double[][] m = La.copy(a);
        double d = 1;
        for (int c = 0; c < m.length; c++) {
            int p = c;
            for (int i = c + 1; i < m.length; i++) if (Math.abs(m[i][c]) > Math.abs(m[p][c])) p = i;
            if (m[p][c] == 0) return 0;
            if (p != c) { double[] t = m[p]; m[p] = m[c]; m[c] = t; d = -d; }
            d *= m[c][c];
            for (int i = c + 1; i < m.length; i++) { double f = m[i][c] / m[c][c]; for (int j = c; j < m.length; j++) m[i][j] -= f * m[c][j]; }
        }
        return d;
    }

    /** One input: values, and orders r (denominator), s (numerator), b (delay). */
    record Input(String name, double[] x, int r, int s, int b) {}

    /**
     * y = c + sum of [w(B)/d(B)] B^b x + noise, with noise a seasonal ARMA; differences are taken first. Plain regressors enter as
     * inputs with r = s = b = 0.
     */
    static ArimaFit fit(String name, double[] y0, List<Input> in, int[] o, int[] so, int sea) {
        Estim.need(so[0] + so[1] + so[2] == 0 || sea > 1, "give the length of the season.");
        int n0 = y0.length, r = 0, skip = 0;
        for (Input i : in) { n0 = Math.min(n0, i.x.length); r += i.r; skip = Math.max(skip, i.s + i.b); Estim.need(i.r >= 0 && i.s >= 0 && i.b >= 0, "the orders r, s and b cannot be negative."); }
        double[] y = ArimaFit.difference(Arrays.copyOf(y0, n0), o[1], so[1], sea);
        List<double[]> xs = new ArrayList<>();
        for (Input i : in) xs.add(ArimaFit.difference(Arrays.copyOf(i.x, n0), o[1], so[1], sea));
        int n = y.length, sk = skip;
        String title = "Transfer function model of " + name;
        List<String> xn = new ArrayList<>();
        for (Input i : in) for (int l = 0; l <= i.s; l++) xn.add(i.name + (i.b + l == 0 ? "(t)" : "(t-" + (i.b + l) + ")"));
        if (r == 0) {
            double[][] x = new double[n - sk][xn.size()];
            for (int t = sk; t < n; t++) { int h = 0; for (int i = 0; i < in.size(); i++) for (int l = 0; l <= in.get(i).s; l++) x[t - sk][h++] = xs.get(i)[t - in.get(i).b - l]; }
            ArimaFit u = ArimaFit.fit(name, Arrays.copyOfRange(y, sk, n), new int[]{o[0], 0, o[2]}, new int[]{so[0], 0, so[2]}, sea, x, xn.toArray(new String[0]), true, true);
            int na = u.ar.length + u.ma.length + u.sar.length + u.sma.length, m = u.coef.length;
            ArimaFit f = new ArimaFit(title);                       // constant and inputs first, noise after them
            int[] ix = new int[m];
            for (int i = 0; i < m; i++) ix[i] = i < m - na ? na + i : i - (m - na);
            f.coef = new double[m]; f.se = new double[m]; f.terms = new String[m]; f.cov = new double[m][m];
            for (int i = 0; i < m; i++) { f.coef[i] = u.coef[ix[i]]; f.se[i] = u.se[ix[i]]; f.terms[i] = u.terms[ix[i]].equals("mean") ? "CONST" : u.terms[ix[i]]; for (int j = 0; j < m; j++) f.cov[i][j] = u.cov[ix[i]][ix[j]]; }
            f.ar = u.ar; f.ma = u.ma; f.sar = u.sar; f.sma = u.sma;
            f.noise = u.noise; f.residuals = u.residuals; f.sigma2 = u.sigma2; f.logLik = u.logLik; f.criteria(n - sk);
            f.s = sea;
            double[] b = Arrays.copyOf(f.coef, m - na);
            f.path = (len, yx) -> effect(b, in, yx, len);
            return f;
        }
        int nx = 1 + xn.size() + r, na = o[0] + o[2] + so[0] + so[2], np = nx + na;
        List<String> tm = new ArrayList<>(List.of("CONST"));
        int g = 0;
        for (Input i : in) { for (int l = 0; l <= i.s; l++) tm.add(xn.get(g++)); for (int l = 1; l <= i.r; l++) tm.add("delta" + l + "." + i.name); }
        tm.addAll(ArimaFit.armaTerms(o[0], o[2], so[0], so[2], sea));
        double[][] X = xs.toArray(new double[0][]);
        int arLag = o[0] + sea * so[0];
        java.util.function.Function<double[], double[]> noise = v -> { double[] e = effect(Arrays.copyOf(v, nx), in, X, n); if (e == null) return null; double[] u = new double[n - sk]; for (int t = sk; t < n; t++) u[t - sk] = y[t] - e[t]; return u; };
        Gls.Resid f = v -> {
            double[] u = noise.apply(v);
            if (u == null) return null;
            return ArimaFit.css(u, ArimaFit.expand(Arrays.copyOfRange(v, nx, nx + o[0]), Arrays.copyOfRange(v, nx + o[0] + o[2], nx + o[0] + o[2] + so[0]), sea),
                    ArimaFit.expand(Arrays.copyOfRange(v, nx + o[0], nx + o[0] + o[2]), Arrays.copyOfRange(v, np - so[2], np), sea), arLag);
        };
        Gls best = null;
        for (double d0 : new double[]{0.1, 0.5, 0.8, -0.4}) {        // the likelihood can have several peaks in the denominator
            double[] st = new double[np];
            int h = 1;
            st[0] = njava.Stats.mean(y);
            for (Input i : in) { h += i.s + 1; for (int l = 0; l < i.r; l++) st[h++] = l == 0 ? d0 : 0; }
            for (int i = nx; i < np; i++) st[i] = 0.1;
            start(st, y, X, in, n, sk);
            try { Gls c = Gls.fit(f, st, false); if (best == null || c.logLik > best.logLik + 1e-7) best = c; } catch (IllegalArgumentException ignored) {}
        }
        Estim.need(best != null, "the transfer function model cannot be estimated with these orders.");
        best = Gls.fit(f, best.par);
        ArimaFit a = new ArimaFit(title);
        a.terms = tm.toArray(new String[0]); a.coef = best.par; a.se = best.se; a.cov = best.cov; a.residuals = La.col(best.res, 0); a.logLik = best.logLik;
        a.sigma2 = La.dot(a.residuals, a.residuals) / a.residuals.length;
        a.noise = noise.apply(a.coef);
        a.ar = Arrays.copyOfRange(a.coef, nx, nx + o[0]); a.ma = Arrays.copyOfRange(a.coef, nx + o[0], nx + o[0] + o[2]);
        a.sar = Arrays.copyOfRange(a.coef, nx + o[0] + o[2], np - so[2]); a.sma = Arrays.copyOfRange(a.coef, np - so[2], np);
        a.s = sea;
        a.criteria(a.residuals.length);
        double[] b = Arrays.copyOf(a.coef, nx);
        a.path = (len, yx) -> effect(b, in, yx, len);
        return a;
    }

    /** Numerator weights by least squares, given the starting denominators. */
    private static void start(double[] st, double[] y, double[][] xs, List<Input> in, int n, int sk) {
        int w = 1;
        for (Input i : in) w += i.s + 1;
        double[][] x = new double[n - sk][w], yy = new double[n - sk][1];
        int c = 1, h = 1;
        int[] at = new int[w];
        for (int i = 0; i < in.size(); i++) {
            Input q = in.get(i);
            double[] f = filter(xs[i], Arrays.copyOfRange(st, h + q.s + 1, h + q.s + 1 + q.r));
            for (int l = 0; l <= q.s; l++) { at[c] = h + l; for (int t = sk; t < n; t++) x[t - sk][c] = f[t - q.b - l]; c++; }
            h += q.s + 1 + q.r;
        }
        for (int t = sk; t < n; t++) { x[t - sk][0] = 1; yy[t - sk][0] = y[t]; }
        try { double[][] b = La.ols(x, yy).b(); for (int i = 0; i < w; i++) st[at[i]] = b[i][0]; } catch (IllegalArgumentException ignored) {}
    }

    /** x(t) + sum d x*(t-l), started at the mean of x as MTS does. */
    private static double[] filter(double[] x, double[] d) {
        if (d.length == 0) return x;
        double m = njava.Stats.mean(x);
        double[] f = new double[x.length];
        for (int t = 0; t < f.length; t++) { f[t] = x[t]; for (int l = 0; l < d.length; l++) f[t] += d[l] * (t - l - 1 >= 0 ? f[t - l - 1] : m); if (!(Math.abs(f[t]) < 1e100)) return null; }
        return f;
    }

    /** Constant plus the effect of the inputs; rows without enough lags use what there is. */
    private static double[] effect(double[] b, List<Input> in, double[][] xs, int n) {
        double[] e = new double[n];
        Arrays.fill(e, b[0]);
        int h = 1;
        for (int i = 0; i < in.size(); i++) {
            Input q = in.get(i);
            double[] f = filter(xs[i], Arrays.copyOfRange(b, h + q.s + 1, h + q.s + 1 + q.r));
            if (f == null) return null;
            for (int l = 0; l <= q.s; l++) for (int t = q.b + l; t < n; t++) e[t] += b[h + l] * f[t - q.b - l];
            h += q.s + 1 + q.r;
        }
        return e;
    }

    // ------------------------------------------------------------------ out-of-sample checks

    /** One-step forecasts of a transfer function model, estimated again at every origin from orig on. */
    static MtsTable backtest(String name, double[] y, List<Input> in, int[] o, int[] so, int sea, int orig) {
        int n = y.length;
        for (Input i : in) n = Math.min(n, i.x.length);
        int cut = o[1] + so[1] * sea, N = n;
        Estim.need(orig > cut + 20 && orig < n, "the first forecast origin must lie between " + (cut + 21) + " and " + (n - 1) + ".");
        double[] err = new double[n - orig];
        java.util.stream.IntStream.range(orig, n).parallel().forEach(t -> {
            List<Input> part = new ArrayList<>();
            for (Input i : in) part.add(new Input(i.name, Arrays.copyOf(i.x, t), i.r, i.s, i.b));
            ArimaFit f = fit(name, Arrays.copyOf(y, t), part, o, so, sea);
            double[] dy = ArimaFit.difference(Arrays.copyOf(y, t + 1), o[1], so[1], sea);
            double[][] xs = new double[in.size()][];
            for (int i = 0; i < xs.length; i++) xs[i] = ArimaFit.difference(Arrays.copyOf(in.get(i).x, t + 1), o[1], so[1], sea);
            int m = dy.length;
            double[] ef = f.path.apply(m, xs), u = new double[m], a = ArimaFit.expand(f.ar, f.sar, sea), ma = ArimaFit.expand(f.ma, f.sma, sea);
            for (int i = 0; i < m; i++) u[i] = dy[i] - ef[i];
            double p = 0;
            for (int l = 0; l < a.length && m - 2 - l >= 0; l++) p += a[l] * u[m - 2 - l];
            for (int l = 0; l < ma.length && f.residuals.length - 1 - l >= 0; l++) p -= ma[l] * f.residuals[f.residuals.length - 1 - l];
            err[t - orig] = u[m - 1] - p;
        });
        return errors("Backtest of the transfer function model of " + name, new double[][]{err}, orig);
    }

    static MtsTable errors(String title, double[][] byStep, int orig) {
        MtsTable t = new MtsTable(title).fact("first origin", "row " + orig).head("step", "forecasts", "bias", "rmse", "mean abs. error");
        double[] rm = new double[byStep.length], ma = new double[byStep.length];
        for (int h = 0; h < byStep.length; h++) {
            double b = 0, s = 0, a = 0;
            for (double e : byStep[h]) { b += e; s += e * e; a += Math.abs(e); }
            int n = byStep[h].length;
            rm[h] = Math.sqrt(s / n); ma[h] = a / n;
            t.row(h + 1, n, b / n, rm[h], ma[h]);
        }
        return t.put("errors", byStep).put("rmse", new double[][]{rm}).put("mae", new double[][]{ma});
    }

    /** Backtest of an ARIMA model of one series: estimated again every reest periods. */
    static MtsTable backtest(String name, double[] y, int[] o, int[] so, int s, int orig, int h, int reest) {
        int n = y.length;
        Estim.need(orig > 20 && orig < n, "the first forecast origin must lie between 21 and " + (n - 1) + ".");
        double[][] e = new double[h][];
        for (int i = 0; i < h; i++) e[i] = new double[Math.max(0, n - orig - i)];
        ArimaFit[] fits = new ArimaFit[(n - orig + reest - 1) / reest];
        java.util.stream.IntStream.range(0, fits.length).parallel().forEach(i -> fits[i] = ArimaFit.fit(name, Arrays.copyOf(y, orig + i * reest), o, so, s, null, null, true, false));
        for (int t = orig; t < n; t++) {
            double[] f = fits[(t - orig) / reest].predict(Arrays.copyOf(y, t), h)[0];
            for (int i = 0; i < h && t + i < n; i++) e[i][t - orig] = y[t + i] - f[i];
        }
        return errors("Backtest of the " + ArimaFit.label(name, o, so, s), e, orig);
    }
}
