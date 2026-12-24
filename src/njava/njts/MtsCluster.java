package njava.njts;

import java.util.*;
import java.util.stream.IntStream;
import njava.Out;

/**
 * Groups series that follow the same autoregression. Every group has its own AR(p) model; the groups and the coefficients are
 * drawn together with a Gibbs sampler.
 */
public final class MtsCluster {
    public final int K, p;
    private final MtsData data;
    /** Posterior means and standard deviations per group: constant, AR coefficients, sigma. */
    public double[][] coef, sd;
    /** Probability of each group (columns) for each series (rows). */
    public double[][] prob;
    /** The most likely group of each series, counted from 1. */
    public int[] group;
    /** Logarithm of the marginal likelihood (harmonic mean), log-likelihood at the posterior means, and BIC. */
    public double marginal, logLik, bic;
    int burn, keep;

    private MtsCluster(MtsData z, int p, int K) { data = z; this.p = p; this.K = K; }

    static MtsCluster fit(MtsData z, int p, int K, int burn, int keep, long seed) {
        Estim.clean(z);
        int N = z.k(), T = z.T(), n = T - p, m = p + 1;
        Estim.need(p >= 1 && K >= 1 && K <= 8, "use p of at least 1 and at most eight groups.");
        Estim.need(N >= K, "there are fewer series than groups.");
        Estim.need(n > 3 * m, T + " rows are too few for an AR(" + p + ").");
        Random g = new Random(seed);
        double[][][] xx = new double[N][][];
        double[][] xy = new double[N][];
        double[] yy = new double[N];
        for (int i = 0; i < N; i++) {
            double[][] x = new double[n][m], y = new double[n][1];
            for (int t = p; t < T; t++) { x[t - p][0] = 1; for (int l = 1; l <= p; l++) x[t - p][l] = z.x[t - l][i]; y[t - p][0] = z.x[t][i]; }
            xx[i] = La.cross(x, x); xy[i] = La.col(La.cross(x, y), 0); yy[i] = La.cross(y, y)[0][0];
        }
        // start: groups by k-means on each series' own AR estimates
        double[][] own = new double[N][m + 1];
        for (int i = 0; i < N; i++) { double[] b = La.mul(La.invSpd(xx[i]), xy[i]); System.arraycopy(b, 0, own[i], 0, m); own[i][m] = Math.log(Math.max(1e-300, ssr(b, xx[i], xy[i], yy[i]) / n)) / 2; }
        int[] s = kmeans(own, K, g);
        double e0 = 3, n0 = 2, s0 = 0.5 * n0, pv = 1e-4;            // weak priors: Dirichlet(3), inverse gamma(1, 0.5), normal(0, 10^4)
        s0 = Math.min(s0, 0.01 * n0 * Arrays.stream(yy).min().orElse(1) / n);   // the prior must stay weak for series with small numbers
        double[][] phi = new double[K][m];
        double[] s2 = new double[K], w = new double[K];
        double[][][] dp = new double[keep][K][m + 1];
        double[][] dw = new double[keep][K];
        int[][] ds = new int[keep][];
        double[] ll = new double[keep];
        Arrays.fill(s2, Arrays.stream(yy).sum() / N / n);
        for (int it = 0; it < burn + keep; it++) {
            int[] cnt = new int[K];
            for (int v : s) cnt[v]++;
            for (int k = 0; k < K; k++) if (cnt[k] == 0) {              // an empty group takes a series at random from a larger one
                int i;
                do i = g.nextInt(N); while (cnt[s[i]] < 2);
                cnt[s[i]]--; s[i] = k; cnt[k]++;
            }
            for (int k = 0; k < K; k++) {
                double[][] a = new double[m][m];
                double[] b = new double[m];
                double q = 0; int c = 0;
                for (int i = 0; i < N; i++) if (s[i] == k) { a = La.add(a, xx[i]); for (int j = 0; j < m; j++) b[j] += xy[i][j]; q += yy[i]; c++; }
                double[][] pr = La.scale(a, 1 / s2[k]);
                for (int j = 0; j < m; j++) { pr[j][j] += pv; b[j] /= s2[k]; }
                double[][] vi = La.invSpd(pr), ch = La.chol(vi);
                double[] mean = La.mul(vi, b);
                for (int j = 0; j < m; j++) { phi[k][j] = mean[j]; }
                double[] u = new double[m];
                for (int j = 0; j < m; j++) u[j] = g.nextGaussian();
                for (int j = 0; j < m; j++) for (int l = 0; l <= j; l++) phi[k][j] += ch[j][l] * u[l];
                double ss = s0 + q;
                double[] bb = new double[m];
                for (int j = 0; j < m; j++) bb[j] = b[j] * s2[k];
                ss += quad(phi[k], a) - 2 * La.dot(phi[k], bb);
                s2[k] = ss / 2 / gamma((n0 + c * (double) n) / 2, g);
            }
            double tot = 0;
            for (int k = 0; k < K; k++) { w[k] = gamma(e0 + cnt[k], g); tot += w[k]; }
            for (int k = 0; k < K; k++) w[k] /= tot;
            double sum = 0;
            int[] ns = new int[N];
            for (int i = 0; i < N; i++) {
                double[] l = new double[K];
                double top = Double.NEGATIVE_INFINITY;
                for (int k = 0; k < K; k++) { l[k] = Math.log(w[k]) + like(phi[k], s2[k], xx[i], xy[i], yy[i], n); top = Math.max(top, l[k]); }
                double t = 0;
                for (int k = 0; k < K; k++) { l[k] = Math.exp(l[k] - top); t += l[k]; }
                sum += top + Math.log(t);
                double u = g.nextDouble() * t;
                int k = 0;
                while (k < K - 1 && (u -= l[k]) > 0) k++;
                ns[i] = k;
            }
            s = ns;
            if (it >= burn) { int r = it - burn; for (int k = 0; k < K; k++) { System.arraycopy(phi[k], 0, dp[r][k], 0, m); dp[r][k][m] = Math.sqrt(s2[k]); dw[r][k] = w[k]; } ds[r] = s.clone(); ll[r] = sum; }
        }
        MtsCluster o = new MtsCluster(z, p, K);
        o.burn = burn; o.keep = keep;
        o.label(dp, ds, dw);
        double low = Arrays.stream(ll).min().orElse(0), h = 0;
        for (double v : ll) h += Math.exp(low - v) / keep;
        o.marginal = low - Math.log(h);
        double[] share = new double[K];
        for (double[] r : o.prob) for (int k = 0; k < K; k++) share[k] += r[k] / N;
        for (int i = 0; i < N; i++) { double top = Double.NEGATIVE_INFINITY; double[] l = new double[K]; for (int k = 0; k < K; k++) { double[] b = Arrays.copyOf(o.coef[k], m); l[k] = Math.log(Math.max(share[k], 1e-12)) + like(b, o.coef[k][m] * o.coef[k][m], xx[i], xy[i], yy[i], n); top = Math.max(top, l[k]); } double t = 0; for (double v : l) t += Math.exp(v - top); o.logLik += top + Math.log(t); }
        o.bic = -2 * o.logLik + (K * (m + 1) + K - 1) * Math.log(N);
        return o;
    }

    private static double quad(double[] b, double[][] a) { return La.dot(b, La.mul(a, b)); }
    private static double ssr(double[] b, double[][] xx, double[] xy, double yy) { return yy - 2 * La.dot(b, xy) + quad(b, xx); }
    private static double like(double[] b, double s2, double[][] xx, double[] xy, double yy, int n) { return -0.5 * (n * Math.log(2 * Math.PI * s2) + ssr(b, xx, xy, yy) / s2); }

    /** Draw from a gamma distribution with scale 1 (Marsaglia and Tsang). */
    static double gamma(double a, Random g) {
        if (a < 1) return gamma(a + 1, g) * Math.pow(g.nextDouble(), 1 / a);
        double d = a - 1.0 / 3, c = 1 / Math.sqrt(9 * d);
        while (true) {
            double x = g.nextGaussian(), v = Math.pow(1 + c * x, 3);
            if (v > 0 && Math.log(g.nextDouble()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
        }
    }

    private static int[] kmeans(double[][] x0, int K, Random g) {
        int n = x0.length, m = x0[0].length;
        double[][] x = La.center(x0);
        for (int j = 0; j < m; j++) { double s = Math.max(1e-300, njava.Stats.sd(La.col(x, j))); for (double[] r : x) r[j] /= s; }
        int[] best = null;
        double low = Double.POSITIVE_INFINITY;
        for (int tr = 0; tr < 30; tr++) {
            double[][] c = new double[K][];
            for (int k = 0; k < K; k++) c[k] = x[g.nextInt(n)].clone();
            int[] s = new int[n];
            double cost = 0;
            for (int it = 0; it < 100; it++) {
                double nc = 0;
                double[][] sum = new double[K][m];
                int[] cnt = new int[K];
                for (int i = 0; i < n; i++) { double b = Double.POSITIVE_INFINITY; for (int k = 0; k < K; k++) { double d = dist(x[i], c[k]); if (d < b) { b = d; s[i] = k; } } nc += b; cnt[s[i]]++; for (int j = 0; j < m; j++) sum[s[i]][j] += x[i][j]; }
                for (int k = 0; k < K; k++) if (cnt[k] > 0) for (int j = 0; j < m; j++) c[k][j] = sum[k][j] / cnt[k];
                if (it > 0 && Math.abs(nc - cost) < 1e-12) break;
                cost = nc;
            }
            if (cost < low) { low = cost; best = s.clone(); }
        }
        return best;
    }

    private static double dist(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return s; }

    /** Gives the groups the same names in every draw: each draw is permuted to lie closest to the running means. */
    private void label(double[][][] d, int[][] s, double[][] w) {
        int m = d[0][0].length, R = d.length, N = s[0].length;
        double[] sc = new double[m];
        for (int j = 0; j < m; j++) { double a = 0, b = 0; for (double[][] r : d) for (double[] v : r) { a += v[j]; b += v[j] * v[j]; } a /= R * K; sc[j] = Math.sqrt(Math.max(1e-300, b / (R * K) - a * a)); }
        List<int[]> perms = new ArrayList<>();
        perm(new int[K], 0, perms);
        int[][] pick = new int[R][];
        for (int[] q : pick) if (q == null) break;
        for (int r = 0; r < R; r++) pick[r] = perms.get(0);
        double[][] c = La.copy(d[R - 1]);
        for (int it = 0; it < 20; it++) {
            boolean same = it > 0;
            for (int r = 0; r < R; r++) {
                double[][] cost = new double[K][K];
                for (int a = 0; a < K; a++) for (int b = 0; b < K; b++) for (int j = 0; j < m; j++) cost[a][b] += Math.pow((d[r][a][j] - c[b][j]) / sc[j], 2);
                double low = Double.POSITIVE_INFINITY; int[] b = null;
                for (int[] q : perms) { double v = 0; for (int a = 0; a < K; a++) v += cost[a][q[a]]; if (v < low) { low = v; b = q; } }
                if (!Arrays.equals(b, pick[r])) same = false;
                pick[r] = b;
            }
            c = new double[K][m];
            for (int r = 0; r < R; r++) for (int a = 0; a < K; a++) for (int j = 0; j < m; j++) c[pick[r][a]][j] += d[r][a][j] / R;
            if (same) break;
        }
        Integer[] by = new Integer[K];                              // groups by size, largest first
        double[][] pr = new double[N][K];
        for (int r = 0; r < R; r++) for (int i = 0; i < N; i++) pr[i][pick[r][s[r][i]]] += 1.0 / R;
        double[] size = new double[K];
        for (double[] v : pr) for (int k = 0; k < K; k++) size[k] += v[k];
        for (int k = 0; k < K; k++) by[k] = k;
        Arrays.sort(by, (a, b) -> Double.compare(size[b], size[a]));
        coef = new double[K][]; sd = new double[K][m]; prob = new double[N][K]; group = new int[N];
        for (int k = 0; k < K; k++) {
            coef[k] = c[by[k]];
            for (int r = 0; r < R; r++) for (int a = 0; a < K; a++) if (pick[r][a] == by[k]) for (int j = 0; j < m; j++) sd[k][j] += Math.pow(d[r][a][j] - coef[k][j], 2) / R;
            for (int j = 0; j < m; j++) sd[k][j] = Math.sqrt(sd[k][j]);
            for (int i = 0; i < N; i++) prob[i][k] = pr[i][by[k]];
        }
        for (int i = 0; i < N; i++) { for (int k = 1; k < K; k++) if (prob[i][k] > prob[i][group[i]]) group[i] = k; group[i]++; }
    }

    private static void perm(int[] q, int at, List<int[]> out) {
        if (at == q.length) { out.add(q.clone()); return; }
        for (int v = 0; v < q.length; v++) { boolean used = false; for (int i = 0; i < at; i++) used |= q[i] == v; if (!used) { q[at] = v; perm(q, at + 1, out); } }
    }

    /** The names of the series in a group (counted from 1). */
    public String[] members(int g) { return IntStream.range(0, group.length).filter(i -> group[i] == g).mapToObj(i -> data.names[i]).toArray(String[]::new); }

    /** Prints the groups. */
    public MtsCluster summary() { System.out.println(text()); return this; }

    String text() {
        StringBuilder o = new StringBuilder(Out.title("Model-based clustering: " + K + " groups with an AR(" + p + ")")).append('\n');
        o.append(Out.kv("data", data.k() + " series, " + data.T() + " rows")).append('\n').append(Out.kv("sampler", burn + " draws to warm up, " + keep + " kept")).append('\n');
        o.append(Out.kv("log marginal", Out.f(marginal, 2), "BIC", Out.f(bic, 2))).append('\n');
        String[] h = new String[p + 3];
        h[0] = "group"; h[1] = "constant"; h[p + 2] = "sigma";
        for (int l = 1; l <= p; l++) h[l + 1] = "phi" + l;
        String[][] r = new String[2 * K][h.length];
        for (int k = 0; k < K; k++) { r[2 * k][0] = String.valueOf(k + 1); r[2 * k + 1][0] = ""; for (int j = 0; j < h.length - 1; j++) { r[2 * k][j + 1] = MtsVol.num(coef[k][j]); r[2 * k + 1][j + 1] = "(" + MtsVol.num(sd[k][j]) + ")"; } }
        boolean[] right = new boolean[h.length];
        Arrays.fill(right, 1, h.length, true);
        o.append(Out.section("Coefficients (posterior mean, standard deviation)")).append('\n').append(Out.block(h, r, right, 1));
        o.append(Out.section("Groups")).append('\n');
        for (int k = 1; k <= K; k++) { String[] m = members(k); o.append(Out.kv("group " + k + " (" + m.length + ")", String.join(" ", m))).append('\n'); }
        List<String> un = new ArrayList<>();
        for (int i = 0; i < group.length; i++) if (prob[i][group[i] - 1] < 0.8) un.add(data.names[i]);
        o.append(Out.reading(un.isEmpty() ? "Every series belongs to its group with a probability of at least 80%." : "Unclear cases, below 80%: " + String.join(", ", un) + ".")).append('\n');
        o.append(Out.reading("Compare numbers of groups: a higher log marginal and a lower BIC are better.")).append('\n');
        return Out.fit(o.append(Out.end()));
    }

    @Override public String toString() { return "Clustering of " + data.k() + " series into " + K + " groups (type .summary() for details)"; }
}
