package njava.njts;

import java.awt.Color;
import java.util.*;
import njava.Plot;
import org.knowm.xchart.XYChart;
import org.knowm.xchart.internal.chartpart.Chart;
import org.knowm.xchart.style.Styler;

/** The charts of NJTS. */
final class MtsCharts {
    private MtsCharts() {}

    static final Color[] COLORS = {Plot.BLUE, Plot.ORANGE, Plot.GREEN, new Color(120, 80, 170), new Color(0, 150, 160), Plot.RED, new Color(210, 170, 0), new Color(200, 90, 160), Plot.GREY, new Color(140, 100, 60)};
    /** A figure holds at most this many panels; further series are left out of the picture. */
    private static final int MOST = 12;

    static Plot.Figure figure(String title, int cols, List<XYChart> c) {
        return Plot.show(title, (c.size() + cols - 1) / cols, cols, c.toArray(new Chart<?, ?>[0]));
    }

    private static int wide(int n) { return n == 1 ? 1 : n <= 4 ? (n == 3 ? 1 : 2) : n <= 9 ? 3 : 4; }

    private static String name(String s) { return njava.Stats.shorten(s, 16); }

    private static XYChart panel(String title, String x, String y) {
        XYChart c = Plot.small(title, x, y);
        c.getStyler().setYAxisDecimalPattern("#,##0.####");
        return c;
    }

    private static void line(XYChart c, String n, double[] x, double[] y, Color col, float w) {
        List<double[]> p = new ArrayList<>();
        for (int i = 0; i < x.length; i++) if (!Double.isNaN(y[i])) p.add(new double[]{x[i], y[i]});
        if (p.isEmpty()) return;
        double[] a = new double[p.size()], b = new double[a.length];
        for (int i = 0; i < a.length; i++) { a[i] = p.get(i)[0]; b[i] = p.get(i)[1]; }
        int e = a.length - 1;                                         // XChart puts a tick on every few data points when they are equally spaced
        if (e > 1) a[e] -= 0.03 * (a[e] - a[e - 1]);
        Plot.ser(c, n, a, b, col, false).setLineWidth(w);
    }

    private static void level(XYChart c, String n, double x0, double x1, double y, Color col) {
        var s = Plot.ser(c, n, new double[]{x0, x1}, new double[]{y, y}, col, false);
        s.setLineWidth(1f);
        s.setShowInLegend(false);
    }

    private static void axis(XYChart c, double[] t) {
        boolean year = t[0] > 1000;
        c.getStyler().setXAxisDecimalPattern(year ? "0" : "#,##0");
        c.getStyler().setXAxisMin(t[0]).setXAxisMax(t[t.length - 1]);
    }

    /** Line charts of all series, one panel each. */
    static Plot.Figure series(String title, MtsData z) {
        List<XYChart> l = new ArrayList<>();
        for (int j = 0; j < Math.min(MOST, z.k()); j++) {
            XYChart c = panel(z.names[j], "", "");
            line(c, z.names[j], z.time, La.col(z.x, j), COLORS[j % COLORS.length], 1.4f);
            axis(c, z.time);
            l.add(c);
        }
        return figure(some(title, l.size(), z.k()), l.size() <= 4 ? 1 : wide(l.size()), l);
    }

    /** All series in one panel; with many series only the shape of the whole matters, so there is no legend. */
    static Plot.Figure together(String title, MtsData z) {
        XYChart c = panel(title, "", "");
        for (int j = 0; j < z.k(); j++) line(c, z.names[j], z.time, La.col(z.x, j), COLORS[j % COLORS.length], z.k() > COLORS.length ? 0.8f : 1.5f);
        axis(c, z.time);
        if (z.k() > 1 && z.k() <= COLORS.length) Plot.compactLegend(c, Styler.LegendPosition.InsideNW);
        return figure(title, 1, List.of(c));
    }

    private static String some(String title, int shown, int all) { return shown < all ? title + " (the first " + shown + " of " + all + ")" : title; }

    /** Several lines in one panel. */
    static Plot.Figure lines(String title, String y, double[] x, String[] names, double[][] cols) {
        XYChart c = panel(title, "", y);
        for (int j = 0; j < Math.min(COLORS.length, names.length); j++) line(c, names[j], x, cols[j], COLORS[j], 1.5f);
        axis(c, x);
        if (names.length > 1) Plot.compactLegend(c, Styler.LegendPosition.InsideNW);
        return figure(title, 1, List.of(c));
    }

    static Plot.Figure panels(String title, double[] x, String[] names, double[][] cols) {
        List<XYChart> l = new ArrayList<>();
        for (int j = 0; j < Math.min(MOST, names.length); j++) { XYChart c = panel(names[j], "", ""); line(c, names[j], x, cols[j], COLORS[j % COLORS.length], 1.3f); axis(c, x); l.add(c); }
        return figure(some(title, l.size(), names.length), l.size() <= 4 ? 1 : wide(l.size()), l);
    }

    static MtsTable irfTable(String title, String[] resp, String[] shock, double[][][] w, boolean orth) {
        int h = w.length - 1, k = resp.length, m = shock.length;
        MtsTable t = new MtsTable("Impulse responses").fact("model", title).fact("shocks", orth ? "orthogonal, one standard deviation, in the order " + String.join(", ", shock) : "one unit of each " + "shock");
        String[] hd = new String[k + 3];
        hd[0] = "shock"; hd[1] = "period";
        System.arraycopy(resp, 0, hd, 2, k);
        hd = Arrays.copyOf(hd, k + 2);
        t.head(hd);
        double[][] cum = new double[m][k];
        for (int s = 0; s < m; s++) for (int i = 0; i <= h; i++) {
            Object[] r = new Object[k + 2];
            r[0] = i == 0 ? shock[s] : ""; r[1] = i;
            for (int j = 0; j < k; j++) { r[j + 2] = w[i][j][s]; cum[s][j] += w[i][j][s]; }
            t.row(r);
        }
        t.print("Sum over all " + (h + 1) + " periods (rows: shocks)", shock, resp, cum).put("cumulative", cum);
        t.chart = () -> {
            List<XYChart> l = new ArrayList<>();
            int kk = Math.min(k, 5), mm = Math.min(m, 5);
            double[] x = new double[h + 1];
            for (int i = 0; i <= h; i++) x[i] = i;
            for (int j = 0; j < kk; j++) for (int s = 0; s < mm; s++) {
                XYChart c = panel(name(shock[s]) + " -> " + name(resp[j]), "", "");
                double[] y = new double[h + 1];
                for (int i = 0; i <= h; i++) y[i] = w[i][j][s];
                level(c, "zero", 0, h, 0, Plot.GREY);
                line(c, "response", x, y, Plot.BLUE, 2f);
                c.getStyler().setXAxisDecimalPattern("0");
                l.add(c);
            }
            return figure("Impulse responses", mm, l);
        };
        return t;
    }

    static double[] future(double[] time, int orig, int h) {
        double[] r = new double[h];
        double step = orig > 1 ? (time[orig - 1] - time[0]) / (orig - 1) : 1;
        double near = Math.rint(1 / step);
        if (step < 1 && near >= 1 && Math.abs(1 / step - near) < 0.02 * near) step = 1 / near;
        for (int i = 0; i < h; i++) r[i] = orig + i < time.length ? time[orig + i] : time[orig - 1] + (i + 1) * step;
        return r;
    }

    static Plot.Figure fan(String title, MtsData z, int orig, double[] tm, double[][] pred, double[][] sd) {
        int h = tm.length, from = Math.max(0, orig - Math.max(24, 5 * h)), n = Math.min(z.T(), orig + h);
        List<XYChart> l = new ArrayList<>();
        for (int j = 0; j < Math.min(MOST, z.k()); j++) {
            XYChart c = panel(z.names[j], "", "");
            double[] x = new double[h + 1], y = new double[h + 1], lo = new double[h + 1], hi = new double[h + 1];
            x[0] = z.time[orig - 1]; y[0] = lo[0] = hi[0] = z.x[orig - 1][j];
            for (int i = 0; i < h; i++) { x[i + 1] = tm[i]; y[i + 1] = pred[i][j]; lo[i + 1] = pred[i][j] - 1.96 * sd[i][j]; hi[i + 1] = pred[i][j] + 1.96 * sd[i][j]; }
            Plot.band(c, "95% interval", x, lo, hi, Plot.ORANGE);
            line(c, "data", Arrays.copyOfRange(z.time, from, n), La.col(La.rows(z.x, from, n), j), Plot.BLUE, 1.6f);
            line(c, "forecast", x, y, Plot.ORANGE, 2f);
            if (z.time[0] > 1000) c.getStyler().setXAxisDecimalPattern("0");
            l.add(c);
        }
        Plot.Figure f = new Plot.Figure("Forecasts: " + title, (l.size() + wide(l.size()) - 1) / wide(l.size()), wide(l.size()), List.copyOf(l));
        f.key("data", Plot.BLUE, "solid", 1.6f).key("forecast", Plot.ORANGE, "solid", 2f).key("95% interval", Plot.ORANGE, "band", 1f);
        return Plot.show(f);
    }

    private static XYChart bars(String title, double[] r, int from, double band) {
        XYChart c = panel(title, "", "");
        int h = r.length - 1;
        if (band > 0) Plot.band(c, "band", new double[]{from - 0.5, h + 0.5}, new double[]{-band, -band}, new double[]{band, band}, Plot.GREY);
        for (int l = from; l <= h; l++) Plot.ser(c, "lag" + l, new double[]{l, l}, new double[]{0, r[l]}, Plot.BLUE, false).setLineWidth(3f).setLineStyle(org.knowm.xchart.style.lines.SeriesLines.SOLID);
        level(c, "zero", from - 0.5, h + 0.5, 0, Color.BLACK);
        c.getStyler().setXAxisDecimalPattern("0");
        return c;
    }

    static Plot.Figure ccm(String title, String[] names, double[][][] r, int n, double[] pv) {
        int k = names.length, m = Math.min(4, k);
        List<XYChart> l = new ArrayList<>();
        for (int i = 0; i < m; i++) for (int j = 0; j < m; j++) {
            double[] v = new double[r.length];
            for (int h = 0; h < v.length; h++) v[h] = r[h][i][j];
            l.add(bars(i == j ? name(names[i]) : name(names[i]) + " on past " + name(names[j]), v, 1, 2 / Math.sqrt(n)));
        }
        return figure(title, m, l);
    }

    private static XYChart dots(String title, double[] pv) {
        XYChart c = panel(title, "m", "p-value");
        int m = pv.length;
        List<Integer> ok = new ArrayList<>();
        for (int i = 0; i < m; i++) if (!Double.isNaN(pv[i])) ok.add(i);
        double[] x = ok.stream().mapToDouble(i -> i + 1).toArray(), y = ok.stream().mapToDouble(i -> pv[i]).toArray();
        if (x.length > 0) Plot.ser(c, "p-value", x, y, Plot.BLUE, true).setLineStyle(org.knowm.xchart.style.lines.SeriesLines.NONE);
        level(c, "5%", 0.5, m + 0.5, 0.05, Plot.RED);
        c.getStyler().setYAxisMin(-0.02).setYAxisMax(1.02).setXAxisDecimalPattern("0");
        return c;
    }

    static Plot.Figure pvalues(String title, double[] pv) { return figure(title, 1, List.of(dots(title + " (red line: 5%)", pv))); }

    static Plot.Figure checks(String title, MtsData e, double[][][] r, double[] cp, double[] pv) {
        List<XYChart> l = new ArrayList<>();
        int m = Math.min(3, e.k());
        for (int j = 0; j < m; j++) {
            XYChart c = panel("Residuals: " + name(e.names[j]), "", "");
            line(c, "e", e.time, La.col(e.x, j), COLORS[j], 1.1f);
            level(c, "zero", e.time[0], e.time[e.T() - 1], 0, Plot.GREY);
            axis(c, e.time);
            l.add(c);
        }
        for (int j = 0; j < m; j++) { double[] v = new double[r.length]; for (int h = 0; h < v.length; h++) v[h] = r[h][j][j]; l.add(bars("Autocorrelation: " + name(e.names[j]), v, 1, 2 / Math.sqrt(e.T()))); }
        l.add(dots("p-values, each lag", cp));
        l.add(dots("p-values, Q(m)", pv));
        if (m == 1) return figure(title, 2, l);
        while (l.size() > 2 * m + 2) l.remove(l.size() - 1);
        if (m == 3) { XYChart q = panel("Quantiles against the normal", "", ""); l.add(q); var d = Plot.ser(q, "normal", new double[]{-3, 3}, new double[]{-3, 3}, Plot.GREY, false); d.setLineWidth(1f); d.setShowInLegend(false); for (int j = 0; j < m; j++) qq(q, name(e.names[j]), La.col(e.x, j), COLORS[j]); Plot.compactLegend(q, Styler.LegendPosition.InsideNW); }
        return figure(title, m, l);
    }

    private static void qq(XYChart c, String n, double[] v, Color col) {
        double m = njava.Stats.mean(v), s = njava.Stats.sd(v);
        double[] y = v.clone(), x = new double[v.length];
        Arrays.sort(y);
        for (int i = 0; i < y.length; i++) { y[i] = (y[i] - m) / s; x[i] = La.qnorm((i + 0.5) / y.length); }
        line(c, n, x, y, col, 1.4f);
        c.getStyler().setXAxisDecimalPattern("0.#");
    }

    static Plot.Figure shares(String title, String[] names, double[][][] sh) {
        int h = sh.length, k = names.length;
        double[] x = new double[h];
        for (int i = 0; i < h; i++) x[i] = i + 1;
        List<XYChart> l = new ArrayList<>();
        for (int a = 0; a < Math.min(MOST, k); a++) {
            XYChart c = panel(names[a], "step", "%");
            double[] lo = new double[h];
            for (int b = 0; b < k; b++) {
                double[] hi = lo.clone();
                for (int i = 0; i < h; i++) hi[i] += sh[i][a][b];
                Color q = COLORS[b % COLORS.length];
                Plot.band(c, names[b], x, lo, hi, q).setFillColor(new Color(q.getRed(), q.getGreen(), q.getBlue(), 170));
                lo = hi;
            }
            c.getStyler().setYAxisMin(0.0).setYAxisMax(100.0).setXAxisDecimalPattern("0");
            l.add(c);
        }
        int w = wide(l.size());
        Plot.Figure f = new Plot.Figure(title, (l.size() + w - 1) / w, w, List.copyOf(l));
        for (int b = 0; b < Math.min(k, COLORS.length); b++) f.key(names[b], COLORS[b], "box", 1f);
        return Plot.show(f);
    }

    /** Share of the variance of each component with the running total. */
    static Plot.Figure scree(String title, double[] v) {
        XYChart a = panel("Variance of each component", "component", ""), b = panel("Share explained by the first components, %", "component", "");
        int n = Math.min(v.length, 20);
        double[] x = new double[n], c = new double[n];
        double s = 0, tot = 0;
        for (double d : v) tot += d;
        for (int i = 0; i < n; i++) { x[i] = i + 1; s += v[i]; c[i] = 100 * s / tot; }
        Plot.ser(a, "variance", x, Arrays.copyOf(v, n), Plot.BLUE, true).setLineWidth(1.6f);
        Plot.ser(b, "share", x, c, Plot.ORANGE, true).setLineWidth(1.6f);
        for (XYChart q : List.of(a, b)) q.getStyler().setXAxisDecimalPattern("0");
        b.getStyler().setYAxisMin(0.0).setYAxisMax(102.0);
        return figure(title, 2, List.of(a, b));
    }
}
