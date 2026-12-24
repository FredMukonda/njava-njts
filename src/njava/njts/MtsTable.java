package njava.njts;

import java.util.*;
import njava.Out;
import tech.tablesaw.api.*;

/**
 * The result of a test or another tool: a table, facts above it, a reading below it, and named matrices and numbers that the next
 * step may need. {@code show()} prints it; {@code col("p-value")}, {@code value("AIC")} and {@code get("beta")} give the numbers.
 */
public final class MtsTable {
    public final String title;
    private final List<String> facts = new ArrayList<>();
    private String[] head = new String[0];
    private final List<Object[]> rows = new ArrayList<>();
    private final StringBuilder reading = new StringBuilder();
    private final Map<String, double[][]> mats = new LinkedHashMap<>();
    private final Map<String, Double> nums = new LinkedHashMap<>();
    private final List<Object[]> shown = new ArrayList<>();
    private int dec = 4;
    java.util.function.Supplier<njava.Plot.Figure> chart;

    MtsTable(String title) { this.title = title; }

    MtsTable fact(String k, String v) { facts.add(Out.kv(k, v)); return this; }
    MtsTable head(String... h) { head = h; return this; }
    MtsTable row(Object... r) { rows.add(r); return this; }
    MtsTable read(String s) { if (reading.length() > 0) reading.append('\n'); reading.append(s); return this; }
    MtsTable put(String k, double[][] m) { mats.put(k, m); return this; }
    MtsTable put(String k, double v) { nums.put(k, v); return this; }
    MtsTable decimals(int d) { dec = d; return this; }
    /** A further matrix that is printed under the table. */
    MtsTable print(String title, String[] rowNames, String[] colNames, double[][] m) { shown.add(new Object[]{title, rowNames, colNames, m}); return this; }
    MtsTable print(String title, String text) { shown.add(new Object[]{title, text}); return this; }

    /** A matrix of the result, for example get("beta"). */
    public double[][] get(String name) {
        double[][] m = mats.get(name);
        if (m == null) throw new IllegalArgumentException("NJTS: this result has no matrix " + name + ". It has: " + String.join(", ", mats.keySet()) + ".");
        return La.copy(m);
    }

    /** A number of the result, for example value("rank"). */
    public double value(String name) {
        Double v = nums.get(name);
        if (v == null) throw new IllegalArgumentException("NJTS: this result has no number " + name + ". It has: " + String.join(", ", nums.keySet()) + ".");
        return v;
    }

    /** What get and value can give. */
    public String contents() { return "matrices: " + String.join(", ", mats.keySet()) + "; numbers: " + String.join(", ", nums.keySet()) + "; columns: " + String.join(", ", head); }

    /** A numeric column of the table. */
    public double[] col(String name) {
        for (int j = 0; j < head.length; j++) if (head[j].equalsIgnoreCase(name)) {
            double[] c = new double[rows.size()];
            for (int i = 0; i < c.length; i++) c[i] = number(rows.get(i)[j]);
            return c;
        }
        throw new IllegalArgumentException("NJTS: the table has no column " + name + ". It has: " + String.join(", ", head) + ".");
    }

    /** The table as a Tablesaw table. */
    public Table table() {
        Table t = Table.create(title);
        for (int j = 0; j < head.length; j++) {
            boolean num = false;
            for (Object[] r : rows) num |= r[j] instanceof Number || r[j] instanceof Mark;
            String n = head[j].isEmpty() ? "name" : head[j];
            if (num) t.addColumns(DoubleColumn.create(n, col(head[j])));
            else { String[] c = new String[rows.size()]; for (int i = 0; i < c.length; i++) c[i] = String.valueOf(rows.get(i)[j]); t.addColumns(StringColumn.create(n, c)); }
        }
        return t;
    }

    /** A number shown with a mark, such as the star at the lowest value. */
    record Mark(double value, String shown) { @Override public String toString() { return shown; } }

    private static double number(Object v) { return v instanceof Number n ? n.doubleValue() : v instanceof Mark m ? m.value : Double.NaN; }

    static String cell(Object v, int dec) {
        if (v == null) return "";
        if (v instanceof Integer || v instanceof Long) return v.toString();
        if (v instanceof Number d) {
            double z = d.doubleValue(), a = Math.abs(z);
            if (Double.isNaN(z)) return "";
            return a >= 1e7 || a > 0 && a < 1e-5 ? String.format(Locale.US, "%.3g", z) : Out.f(z, dec);
        }
        return v.toString();
    }

    static String matrix(String[] rn, String[] cn, double[][] m, int dec) {
        String[] h = new String[cn.length + 1];
        h[0] = "";
        System.arraycopy(cn, 0, h, 1, cn.length);
        String[][] r = new String[m.length][];
        for (int i = 0; i < m.length; i++) { r[i] = new String[h.length]; r[i][0] = rn[i]; for (int j = 0; j < cn.length; j++) r[i][j + 1] = cell(m[i][j], dec); }
        boolean[] right = new boolean[h.length];
        Arrays.fill(right, 1, right.length, true);
        return Out.block(h, r, right, 1);
    }

    /** Prints the result. */
    public MtsTable show() { System.out.println(text()); return this; }

    String text() {
        StringBuilder o = new StringBuilder(Out.title(title)).append('\n');
        for (String f : facts) o.append(f).append('\n');
        if (!rows.isEmpty()) {
            if (!facts.isEmpty()) o.append('\n');
            String[][] r = new String[rows.size()][head.length];
            boolean[] right = new boolean[head.length];
            for (int i = 0; i < r.length; i++) for (int j = 0; j < head.length; j++) { r[i][j] = cell(rows.get(i)[j], dec); if (rows.get(i)[j] instanceof Number) right[j] = true; }
            o.append(Out.block(head, r, right, 1));
        }
        for (Object[] s : shown) {
            o.append(Out.section((String) s[0])).append('\n');
            o.append(s.length == 2 ? s[1] + "\n" : matrix((String[]) s[1], (String[]) s[2], (double[][]) s[3], dec));
        }
        if (reading.length() > 0) o.append(Out.reading(reading.toString())).append('\n');
        return Out.fit(o.append(Out.end()));
    }

    /** Draws the chart that belongs to the result, where there is one. */
    public njava.Plot.Figure plot() {
        if (chart == null) throw new IllegalStateException("NJTS: this result has no chart.");
        return chart.get();
    }

    @Override public String toString() { return title + " (type .show() for the table)"; }
}
