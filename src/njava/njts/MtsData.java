package njava.njts;

import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.function.DoubleUnaryOperator;
import java.util.stream.Stream;
import njava.Data;
import njava.Out;
import tech.tablesaw.api.*;

/**
 * Several time series side by side: one row per date, one column per series. Every change (log, diff, cols, ...) gives a new
 * object, so steps can be chained: {@code MtsData.read("gdp.csv").cols("uk ca us").log().diff().times(100)}.
 */
public final class MtsData {
    /** Values, [row][series]. */
    public final double[][] x;
    public final String[] names;
    /** Time of each row: decimal years when they are known, otherwise 1, 2, 3, ... */
    public final double[] time;

    MtsData(double[][] x, String[] names, double[] time) {
        if (x.length == 0 || x[0].length == 0) throw new IllegalArgumentException("NJTS: there are no observations left.");
        this.x = x;
        this.names = names != null ? names : defaults(x[0].length);
        if (this.names.length != x[0].length) throw new IllegalArgumentException("NJTS: " + this.names.length + " names for " + x[0].length + " series.");
        if (time == null) { time = new double[x.length]; for (int i = 0; i < time.length; i++) time[i] = i + 1; }
        this.time = time;
    }

    private static String[] defaults(int k) { String[] n = new String[k]; for (int i = 0; i < k; i++) n[i] = "z" + (i + 1); return n; }

    // ------------------------------------------------------------------ making

    /** From a matrix with one row per date. */
    public static MtsData of(double[][] x, String... names) { return new MtsData(La.copy(x), names.length == 0 ? null : list(names, x[0].length), null); }

    /** From series: of("gdp rate", gdp, rate). Rows with a missing value are dropped. */
    public static MtsData of(String names, double[]... series) {
        int n = series[0].length;
        double[][] x = new double[n][series.length];
        for (int j = 0; j < series.length; j++) {
            if (series[j].length != n) throw new IllegalArgumentException("NJTS: the series have different lengths (" + n + " and " + series[j].length + ").");
            for (int i = 0; i < n; i++) x[i][j] = series[j][i];
        }
        return new MtsData(x, list(new String[]{names}, series.length), null).complete();
    }

    /**
     * From a Tablesaw table, for example from the wdi, imf, macrozm or freddata packages: of(table, "growth inflation"). Without names
     * every numeric column is taken. A year column, or year and month columns, gives the time axis. Rows with a missing value are dropped.
     */
    public static MtsData of(Table t, String... cols) {
        List<String> all = new ArrayList<>(), use = new ArrayList<>();
        for (var c : t.columns()) if (c instanceof NumericColumn<?>) all.add(c.name());
        if (cols.length == 0) use.addAll(all); else use.addAll(Arrays.asList(split(cols)));
        double[][] x = new double[t.rowCount()][all.size()];
        for (int j = 0; j < all.size(); j++) { double[] c = Data.col(t, all.get(j)); for (int i = 0; i < x.length; i++) x[i][j] = c[i]; }
        MtsData full = withTime(x, all.toArray(new String[0]));
        double[] time = full.time;
        for (var c : t.columns()) if (c instanceof DateColumn d) { time = new double[t.rowCount()]; for (int i = 0; i < time.length; i++) { var v = d.get(i); time[i] = v == null ? Double.NaN : v.getYear() + (v.getDayOfYear() - 1) / 365.25; } break; }
        MtsData r = new MtsData(full.x, full.names, time);
        if (cols.length == 0) for (String s : List.of("year", "month", "mon", "quarter", "day", "date")) use.removeIf(u -> u.equalsIgnoreCase(s));
        return r.cols(use.toArray(new String[0])).complete();
    }

    /**
     * Reads a text file with columns separated by blanks, tabs, commas or semicolons, with or without a line of names. A bare file name
     * is looked for in the working folder, in the data folders of NJava, and in the folders below Documents whose name starts with NJTS, also
     * inside the zip files there.
     * Columns called year and mon (or month), or a date such as 19610131, give the time axis.
     */
    public static MtsData read(String file) {
        Path p = Path.of(file);
        byte[] bytes = find(file);
        List<String[]> rows = new ArrayList<>();
        for (String l : new String(bytes, java.nio.charset.StandardCharsets.ISO_8859_1).split("\r\n|\n|\r")) {
            l = l.replace("\u00ef\u00bb\u00bf", "").replace("\"", "").strip();
            if (l.isEmpty() || l.startsWith("#")) continue;
            rows.add(l.contains(",") ? l.split("\\s*,\\s*", -1) : l.contains(";") ? l.split("\\s*;\\s*", -1) : l.split("\\s+"));
        }
        if (rows.isEmpty()) throw new IllegalArgumentException("NJTS: " + p + " is empty.");
        boolean head = false;
        for (String s : rows.get(0)) if (!isNumber(s)) head = true;
        String[] nm = head ? rows.remove(0) : null;
        int k = rows.get(0).length;
        if (nm != null && nm.length == k - 1) {                    // a column of row labels without a name, as R writes it
            int kk = k;
            rows.replaceAll(r -> Arrays.copyOfRange(r, 1, kk));
            k--;
        }
        if (nm != null && nm.length != k) throw new IllegalArgumentException("NJTS: " + p.getFileName() + " has " + nm.length + " names but " + k + " columns.");
        double[][] x = new double[rows.size()][k];
        double[] iso = null;
        for (int i = 0; i < x.length; i++) {
            String[] r = rows.get(i);
            if (r.length != k) throw new IllegalArgumentException("NJTS: data line " + (i + 1) + " of " + p.getFileName() + " has " + r.length + " columns, the first line has " + k + ".");
            for (int j = 0; j < k; j++) {
                x[i][j] = isNumber(r[j]) && !r[j].isEmpty() && !r[j].equalsIgnoreCase("NA") ? Double.parseDouble(r[j]) : Double.NaN;
                if (r[j].matches("\\d{4}-\\d{2}-\\d{2}")) {
                    if (iso == null) iso = new double[x.length];
                    var d = java.time.LocalDate.parse(r[j]);
                    iso[i] = d.getYear() + (d.getDayOfYear() - 1) / 365.25;
                }
            }
        }
        List<Integer> keep = new ArrayList<>();                    // text columns are left out
        for (int j = 0; j < k; j++) { boolean any = false; for (double[] r : x) any |= !Double.isNaN(r[j]); if (any) keep.add(j); }
        if (keep.isEmpty()) throw new IllegalArgumentException("NJTS: " + p.getFileName() + " has no columns of numbers.");
        double[][] y = new double[x.length][keep.size()];
        String[] ny = nm == null ? null : new String[keep.size()];
        for (int j = 0; j < keep.size(); j++) { if (ny != null) ny[j] = nm[keep.get(j)]; for (int i = 0; i < y.length; i++) y[i][j] = x[i][keep.get(j)]; }
        MtsData d = withTime(y, ny != null ? ny : defaults(keep.size()));
        return (iso != null ? new MtsData(d.x, d.names, iso) : d).gaps();
    }

    private static boolean isNumber(String s) {
        if (s.isEmpty() || s.equalsIgnoreCase("NA") || s.equals(".")) return true;
        try { Double.parseDouble(s); return true; } catch (NumberFormatException e) { return false; }
    }

    /** The content of a file: the path itself, the data folders of NJava, then the NJTS folders below Documents and the zip files in them. */
    private static byte[] find(String file) {
        try {
            Path p = Path.of(file);
            if (Files.isRegularFile(p)) return Files.readAllBytes(p);
            List<Path> roots = new ArrayList<>(List.of(Path.of("data")));
            try { for (var d : njava.Pkg.list()) roots.add(d.dir.resolve("data")); } catch (Exception ignored) {}
            for (Path r : roots) if (Files.isRegularFile(r.resolve(file))) return Files.readAllBytes(r.resolve(file));
            String own = System.getProperty("njts.data"), home = System.getProperty("user.home");
            byte[] f = own == null ? null : walk(Path.of(own), file);
            for (String d : List.of("Documents", "OneDrive/Documents")) {
                Path docs = Path.of(home, d);
                if (f != null || !Files.isDirectory(docs)) continue;
                List<Path> dirs;
                try (Stream<Path> s = Files.list(docs)) { dirs = s.filter(Files::isDirectory).filter(q -> q.getFileName().toString().toUpperCase().startsWith("NJTS")).sorted().toList(); }
                for (Path q : dirs) if (f == null) f = walk(q, file);
            }
            if (f != null) return f;
        } catch (IOException e) { throw new RuntimeException("NJTS: cannot read " + file, e); }
        String name = file.replace('\\', '/');
        throw new IllegalArgumentException("NJTS: cannot find " + file + ". Give the full path, with / between folders, for example C:/Users/me/Documents/" + name.substring(name.lastIndexOf('/') + 1) + ".");
    }

    private static byte[] walk(Path root, String name) throws IOException {
        List<Path> all;
        try (Stream<Path> s = Files.walk(root.toRealPath(), 14)) { all = s.filter(Files::isRegularFile).sorted().toList(); }
        catch (java.io.UncheckedIOException e) { return null; }
        for (Path p : all) if (p.getFileName().toString().equalsIgnoreCase(name)) return Files.readAllBytes(p);
        for (Path p : all) if (p.getFileName().toString().toLowerCase().endsWith(".zip")) {
            try (var z = new java.util.zip.ZipFile(p.toFile())) {
                for (var e : Collections.list(z.entries())) {
                    String n = e.getName().replace('\\', '/');
                    if (!e.isDirectory() && n.substring(n.lastIndexOf('/') + 1).equalsIgnoreCase(name)) try (var in = z.getInputStream(e)) { return in.readAllBytes(); }
                }
            } catch (java.util.zip.ZipException e) { /* not a readable zip file */ }
        }
        return null;
    }

    private static MtsData withTime(double[][] x, String[] names) {
        int y = at(names, "year"), m = Math.max(at(names, "mon"), at(names, "month")), q = Math.max(at(names, "quarter"), at(names, "qtr")), dd = at(names, "date"), day = at(names, "day");
        double[] t = null;
        if (y >= 0) {
            t = new double[x.length];
            for (int i = 0; i < t.length; i++) t[i] = x[i][y] + (m >= 0 ? (x[i][m] - 1) / 12 : q >= 0 ? (x[i][q] - 1) / 4 : 0) + (m >= 0 && day >= 0 ? (x[i][day] - 1) / 366 : 0);
        } else if (dd >= 0 && x[0][dd] > 1e7) {
            t = new double[x.length];
            for (int i = 0; i < t.length; i++) { int v = (int) x[i][dd]; t[i] = v / 10000 + (v / 100 % 100 - 1) / 12.0 + (v % 100 - 1) / 366.0; }
        }
        return new MtsData(x, names, t);
    }

    private static int at(String[] names, String s) { for (int i = 0; i < names.length; i++) if (names[i].equalsIgnoreCase(s)) return i; return -1; }

    static String[] split(String... s) {
        if (s.length != 1) return s;
        String v = s[0].strip();
        return v.contains(",") ? v.split("\\s*,\\s*") : v.split("\\s+");
    }

    private static String[] list(String[] s, int k) {
        if (s.length == k) return s.clone();
        String[] r = split(s);
        if (r.length != k) throw new IllegalArgumentException("NJTS: " + r.length + " names for " + k + " series.");
        return r;
    }

    // ------------------------------------------------------------------ parts

    /** Number of dates. */
    public int T() { return x.length; }
    /** Number of series. */
    public int k() { return names.length; }

    /** Picks series by name: cols("uk ca us") or cols("GDP growth", "Inflation"). */
    public MtsData cols(String... which) {
        String[] w = which.length == 1 && at(names, which[0]) >= 0 ? which : split(which);
        int[] ix = new int[w.length];
        for (int i = 0; i < ix.length; i++) {
            ix[i] = at(names, w[i]);
            if (ix[i] < 0) throw new IllegalArgumentException("NJTS: there is no series called " + w[i] + ". There are: " + String.join(", ", names) + ".");
        }
        return pick(ix);
    }

    /** Picks series from one number to another, counted from 1: cols(3, 5). */
    public MtsData cols(int column) { return cols(column, column); }
    public MtsData cols(int from, int to) {
        if (from < 1 || to > k() || from > to) throw new IllegalArgumentException("NJTS: the series are numbered 1 to " + k() + ".");
        int[] ix = new int[to - from + 1];
        for (int i = 0; i < ix.length; i++) ix[i] = from - 1 + i;
        return pick(ix);
    }

    private MtsData pick(int[] ix) {
        double[][] y = new double[x.length][ix.length];
        String[] n = new String[ix.length];
        for (int j = 0; j < ix.length; j++) { n[j] = names[ix[j]]; for (int i = 0; i < y.length; i++) y[i][j] = x[i][ix[j]]; }
        return new MtsData(y, n, time);
    }

    /** One series by name. */
    public double[] col(String name) { return cols(new String[]{name}).col(1); }
    /** One series by number, counted from 1. */
    public double[] col(int j) { return La.col(x, j - 1); }

    /** Rows from one number to another, counted from 1. */
    public MtsData rows(int from, int to) {
        if (from < 1 || to > T() || from > to) throw new IllegalArgumentException("NJTS: the rows are numbered 1 to " + T() + ".");
        return new MtsData(La.rows(x, from - 1, to), names, Arrays.copyOfRange(time, from - 1, to));
    }

    /** Rows whose time lies between two decimal years, ends included. */
    public MtsData between(double from, double to) {
        int a = 0, b = T();
        while (a < b && time[a] < from - 1e-9) a++;
        while (b > a && time[b - 1] > to + 1e-9) b--;
        if (a == b) throw new IllegalArgumentException("NJTS: there are no rows between " + from + " and " + to + ".");
        return rows(a + 1, b);
    }

    /** Puts the series of another data set beside these; both need the same number of rows. */
    public MtsData with(MtsData o) {
        if (o.T() != T()) throw new IllegalArgumentException("NJTS: " + T() + " and " + o.T() + " rows cannot stand side by side. Cut one with rows(from, to).");
        String[] n = Arrays.copyOf(names, k() + o.k());
        System.arraycopy(o.names, 0, n, k(), o.k());
        return new MtsData(La.cbind(x, o.x), n, time);
    }

    /** New names. */
    public MtsData named(String... n) { return new MtsData(x, list(n, k()), time); }

    /** A regular time axis: startingAt(1980, 4) for quarterly data from the first quarter of 1980; 1980.25 is the second quarter. */
    public MtsData startingAt(double start, int perYear) {
        double[] t = new double[T()];
        for (int i = 0; i < t.length; i++) t[i] = start + i / (double) perYear;
        return new MtsData(x, names, t);
    }

    /** Drops the rows with a missing value, and says so when they lie inside the sample, because lags then reach over the gap. */
    public MtsData complete() {
        List<double[]> r = new ArrayList<>();
        List<Double> t = new ArrayList<>();
        for (int i = 0; i < T(); i++) { boolean ok = true; for (double v : x[i]) ok &= !Double.isNaN(v); if (ok) { r.add(x[i].clone()); t.add(time[i]); } }
        if (r.size() == T()) return this;
        double[] left = t.stream().mapToDouble(Double::doubleValue).toArray();
        List<String> inside = new ArrayList<>();
        for (int i = 0; i < T() && left.length > 0; i++) {
            boolean gone = false;
            for (double v : x[i]) gone |= Double.isNaN(v);
            if (gone && time[i] > left[0] && time[i] < left[left.length - 1]) inside.add(date(time[i]));
        }
        if (!inside.isEmpty()) System.out.println("NJTS: " + inside.size() + " row(s) inside the sample with missing values dropped ("
            + String.join(", ", inside.subList(0, Math.min(5, inside.size()))) + (inside.size() > 5 ? " ..." : "") + "). A lag now reaches over this gap.");
        return new MtsData(r.toArray(new double[0][]), names, left);
    }

    private static String date(double t) { return String.format(Locale.US, "%.2f", t).replace(".00", ""); }

    /** Warns when an otherwise regular time axis jumps, for example from 1991 to 1994. */
    private MtsData gaps() {
        if (T() < 10) return this;
        double[] d = new double[T() - 1];
        for (int i = 0; i < d.length; i++) d[i] = time[i + 1] - time[i];
        double[] o = d.clone();
        Arrays.sort(o);
        double step = o[o.length / 2];
        int same = 0, at = -1;
        for (int i = 0; i < d.length; i++) { if (Math.abs(d[i] - step) < 0.02 * step) same++; else if (d[i] > 1.9 * step && at < 0) at = i; }
        if (at >= 0 && same >= 0.9 * d.length) System.out.println("NJTS: the dates jump from " + date(time[at]) + " to " + date(time[at + 1])
            + ". Rows are missing there, and a lag would reach over this gap.");
        return this;
    }

    // ------------------------------------------------------------------ changes

    /** Applies a function to every value. */
    public MtsData map(DoubleUnaryOperator f) {
        double[][] y = La.copy(x);
        for (double[] r : y) for (int j = 0; j < r.length; j++) r[j] = f.applyAsDouble(r[j]);
        return new MtsData(y, names, time);
    }

    /** Natural logarithms. */
    public MtsData log() {
        for (double[] r : x) for (int j = 0; j < r.length; j++) if (r[j] <= 0) throw new IllegalArgumentException("NJTS: " + names[j] + " has a value of " + r[j] + ", which has no logarithm. For returns use logReturns().");
        return map(Math::log);
    }

    /** Log returns log(1 + r) from simple returns. */
    public MtsData logReturns() { return map(Math::log1p); }
    public MtsData times(double c) { return map(v -> c * v); }

    /** Multiplies one series by a number. */
    public MtsData times(String name, double c) {
        int j = at(names, name);
        if (j < 0) throw new IllegalArgumentException("NJTS: there is no series called " + name + ".");
        double[][] y = La.copy(x);
        for (double[] r : y) r[j] *= c;
        return new MtsData(y, names, time);
    }

    /** First differences. */
    public MtsData diff() { return diff(1); }

    /** Differences over a number of periods, such as 12 for the change on a year ago in monthly data. */
    public MtsData diff(int lag) {
        if (lag < 1 || lag >= T()) throw new IllegalArgumentException("NJTS: a difference over " + lag + " periods needs more than " + lag + " rows.");
        double[][] y = new double[T() - lag][k()];
        for (int i = 0; i < y.length; i++) for (int j = 0; j < k(); j++) y[i][j] = x[i + lag][j] - x[i][j];
        return new MtsData(y, names, Arrays.copyOfRange(time, lag, T()));
    }

    /** Subtracts the mean of each series. */
    public MtsData center() { return new MtsData(La.center(x), names, time); }

    /** Mean 0 and standard deviation 1. */
    public MtsData standardize() {
        double[][] c = La.center(x);
        double[] s = La.diagOf(La.cov(x));
        for (double[] r : c) for (int j = 0; j < r.length; j++) r[j] /= Math.sqrt(s[j]);
        return new MtsData(c, names, time);
    }

    // ------------------------------------------------------------------ looking

    /** A Tablesaw table with the time and the series. */
    public Table table() {
        Table t = Table.create("series");
        t.addColumns(DoubleColumn.create("time", time));
        for (int j = 0; j < k(); j++) t.addColumns(DoubleColumn.create(names[j], La.col(x, j)));
        return t;
    }

    /** Prints the first rows. */
    public void head() { head(6); }
    public void head(int n) {
        String[][] r = new String[Math.min(n, T())][k() + 1];
        for (int i = 0; i < r.length; i++) { r[i][0] = tm(time[i]); for (int j = 0; j < k(); j++) r[i][j + 1] = Out.f(x[i][j], 5); }
        String[] h = new String[k() + 1];
        h[0] = "time";
        System.arraycopy(names, 0, h, 1, k());
        boolean[] right = new boolean[k() + 1];
        Arrays.fill(right, true);
        Out.print(Out.block(h, r, right, 1) + Out.reading(T() + " rows and " + k() + " series."));
    }

    static String tm(double t) { return t == Math.rint(t) ? String.valueOf((long) t) : String.format(Locale.US, "%.2f", t); }

    /** Mean, standard deviation, skewness, excess kurtosis, extremes and the first two autocorrelations of each series. */
    public MtsTable describe() {
        MtsTable t = new MtsTable("Summary of " + k() + " series").fact("rows", T() + "  (" + tm(time[0]) + " to " + tm(time[T() - 1]) + ")");
        t.head("series", "mean", "std.dev.", "skewness", "ex.kurtosis", "min", "max", "acf(1)", "acf(2)");
        for (int j = 0; j < k(); j++) {
            double[] c = La.col(x, j), a = La.acf(c, 2);
            double m = 0, s2 = 0, s3 = 0, s4 = 0;
            int n = c.length;
            for (double v : c) m += v / n;
            for (double v : c) { double d = v - m; s2 += d * d; s3 += d * d * d; s4 += d * d * d * d; }
            double sd = Math.sqrt(s2 / (n - 1)), p = Math.sqrt(s2 / n);
            t.row(names[j], m, sd, s3 / n / (p * p * p), s4 / n / (p * p * p * p) - 3, Arrays.stream(c).min().orElse(0), Arrays.stream(c).max().orElse(0), a[1], a[2]);
        }
        return t;
    }

    /** One panel per series. */
    public njava.Plot.Figure plot() { return MtsCharts.series("Time series", this); }
    /** All series in one panel, for example the 50 states of a country. */
    public njava.Plot.Figure together(String title) { return MtsCharts.together(title, this); }

    /** Writes the series to a csv file. */
    public void save(String file) { Data.writeCsv(table(), file); System.out.println("Saved " + Path.of(file).toAbsolutePath()); }

    @Override public String toString() { return T() + " x " + k() + " series: " + (k() > 12 ? String.join(", ", Arrays.copyOf(names, 12)) + ", ..." : String.join(", ", names)); }
}
