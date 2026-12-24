package njava.njts;

import java.util.*;
import njava.Out;

/**
 * An estimated multivariate volatility model: coefficients, and a covariance (or correlation) matrix for every period.
 * {@code sigma} holds the matrices as rows, column by column, as MCHdiag expects them.
 */
public final class MtsVol {
    public final String title;
    /** The series that the model explains, after the mean equation. */
    public final MtsData data;
    /** One row per period: the k x k matrix, stacked by columns. */
    public final double[][] sigma;
    /** Forecast of the matrix for the next period; null when the model does not give one. */
    public double[][] next;
    public String[] terms = {};
    public double[] coef = {}, se = {};
    public double logLik = Double.NaN;
    /** True when sigma holds correlations of standardised residuals instead of covariances. */
    boolean cor;
    /** True when the series are modelled one by one, without correlations. */
    boolean single;
    final List<String> facts = new ArrayList<>(), notes = new ArrayList<>();
    final List<Object[]> shown = new ArrayList<>();
    final Map<String, double[][]> mats = new LinkedHashMap<>();

    MtsVol(String title, MtsData data, double[][] sigma) { this.title = title; this.data = data; this.sigma = sigma; }

    MtsVol coef(String[] t, double[] c, double[] s) { terms = t; coef = c; se = s; return this; }
    MtsVol show(String title, String[] rn, String[] cn, double[][] m) { shown.add(new Object[]{title, rn, cn, m}); return this; }

    /** The matrix of row t (counted from 1). */
    public double[][] at(int t) {
        Estim.need(t >= 1 && t <= sigma.length, "the row must lie between 1 and " + sigma.length + ".");
        return square(sigma[t - 1], data.k());
    }

    static double[][] square(double[] v, int k) { double[][] m = new double[k][k]; for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) m[i][j] = v[j * k + i]; return m; }
    static double[] stack(double[][] m) { int k = m.length; double[] v = new double[k * k]; for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) v[j * k + i] = m[i][j]; return v; }

    /** Further matrices of the model, for example get("Z"). */
    public double[][] get(String name) {
        Estim.need(mats.containsKey(name), "this model has no matrix " + name + ". It has: " + String.join(", ", mats.keySet()) + ".");
        return La.copy(mats.get(name));
    }

    private int index(String s) {
        for (int i = 0; i < data.k(); i++) if (data.names[i].equalsIgnoreCase(s)) return i;
        throw new IllegalArgumentException("NJTS: there is no series " + s + ". There are: " + String.join(", ", data.names) + ".");
    }

    /** The volatility (standard deviation) of a series over time. */
    public double[] volatility(String series) { int i = index(series), k = data.k(); double[] v = new double[sigma.length]; for (int t = 0; t < v.length; t++) v[t] = Math.sqrt(sigma[t][i * k + i]); return v; }

    /** The correlation of two series over time. */
    public double[] correlation(String a, String b) {
        int i = index(a), j = index(b), k = data.k();
        double[] v = new double[sigma.length];
        for (int t = 0; t < v.length; t++) v[t] = sigma[t][j * k + i] / Math.sqrt(sigma[t][i * k + i] * sigma[t][j * k + j]);
        return v;
    }

    /** Volatilities and correlations as a data set, for further analysis or for saving. */
    public MtsData series() {
        List<double[]> c = new ArrayList<>();
        List<String> n = new ArrayList<>();
        if (!cor) for (String s : data.names) { c.add(volatility(s)); n.add("sd." + s); }
        if (!single) for (int i = 0; i < data.k(); i++) for (int j = i + 1; j < data.k(); j++) { c.add(correlation(data.names[i], data.names[j])); n.add("cor." + data.names[i] + "." + data.names[j]); }
        return new MtsData(La.t(c.toArray(new double[0][])), n.toArray(new String[0]), data.time);
    }

    /** Checks whether volatility is left in the standardised residuals (four tests on m lags). */
    public MtsTable check(int m) { return Checks.mchDiag(data.x, sigma, m); }
    public MtsTable check() { return check(10); }

    /** Prints the model. */
    public MtsVol summary() { System.out.println(text()); return this; }

    String text() {
        StringBuilder o = new StringBuilder(Out.title(title)).append('\n');
        o.append(Out.kv("series", String.join(", ", data.names))).append('\n').append(Out.kv("sample", data.T() + " rows (" + MtsData.tm(data.time[0]) + " to " + MtsData.tm(data.time[data.T() - 1]) + ")")).append('\n');
        if (!Double.isNaN(logLik)) o.append(Out.kv("log-likelihood", Out.f(logLik, 3))).append('\n');
        for (String f : facts) o.append(f).append('\n');
        if (terms.length > 0) {
            String[][] r = new String[terms.length][];
            for (int i = 0; i < r.length; i++) r[i] = new String[]{terms[i], num(coef[i]), num(se[i]), Out.f(coef[i] / se[i], 3), Out.f(La.normp(coef[i] / se[i]), 4)};
            o.append(Out.section("Coefficients")).append('\n').append(Out.block(new String[]{"term", "estimate", "std.dev.", "t", "p"}, r, new boolean[]{false, true, true, true, true}, 1));
        }
        for (Object[] s : shown) o.append(Out.section((String) s[0])).append('\n').append(MtsTable.matrix((String[]) s[1], (String[]) s[2], (double[][]) s[3], 4));
        int k = data.k();
        MtsData v = series();
        String[][] r = new String[Math.min(v.k(), 15)][];
        for (int j = 0; j < r.length; j++) {
            double[] c = v.col(j + 1);
            r[j] = new String[]{v.names[j], num(njava.Stats.mean(c)), num(njava.Stats.min(c)), num(njava.Stats.max(c)), num(c[c.length - 1])};
        }
        o.append(Out.section(cor ? "Correlations over time" : single ? "Volatilities (sd)" : "Volatilities (sd) and correlations over time")).append('\n').append(Out.block(new String[]{"", "mean", "min", "max", "last"}, r, new boolean[]{false, true, true, true, true}, 1));
        for (String n : notes) o.append(Out.reading(n)).append('\n');
        return Out.fit(o.append(Out.end()));
    }

    static String num(double v) { double a = Math.abs(v); return Double.isNaN(v) ? "" : a > 0 && a < 0.01 || a >= 1e5 ? String.format(Locale.US, "%.3g", v) : Out.f(v, 4); }

    /** Draws the volatilities and correlations over time. */
    public njava.Plot.Figure plot() { MtsData v = series(); return MtsCharts.panels(title, data.time, v.names, La.t(v.x)); }

    @Override public String toString() { return title + " (type .summary() for details)"; }
}
