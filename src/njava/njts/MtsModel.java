package njava.njts;

import java.util.*;
import njava.Out;
import njava.Plot;
import njava.Stats;
import tech.tablesaw.api.*;

/**
 * A fitted model for the mean of several series: VAR, VMA, VARMA, seasonal VARMA, Kronecker and scalar-component models, VARX,
 * regression with VAR errors, and error correction models. {@code summary()} prints it; {@code refine}, {@code diagnose},
 * {@code forecast}, {@code irf} and {@code fevd} are the next steps.
 * <p>Signs are those of the textbooks: z(t) = c + Phi1 z(t-1) + ... + a(t) - Theta1 a(t-1) - ...
 */
public final class MtsModel {
    /** VAR, VMA, VARMA, KRON, SCM, SVARMA, VARX, REGTS, ECM1 or ECM. */
    public final String kind;
    public String title;
    public final MtsData data;
    final Layout layout;
    /** Orders of the AR and MA parts (for an ECM, p is the order of the VAR in levels). */
    public int p, q;
    public final boolean constant;
    /** Coefficients, terms in rows (see {@link #terms}) and equations in columns, with standard errors and which ones are estimated. */
    public double[][] coef, se;
    public boolean[][] free;
    public String[] terms;
    /** Constant, AR matrices side by side (k x kp), MA matrices side by side (k x kq); null where the model has none. */
    public double[] Ph0;
    public double[][] Phi, Theta;
    /** Matrix of same-period effects on the left-hand side (Kronecker and scalar-component models), otherwise null. */
    public double[][] lead;
    public double[][] residuals, Sigma;
    public double aic, bic, hq, logLik;
    /** Number of coefficients that the information criteria count. */
    public int npar;
    public boolean converged = true, exact;
    /** Explanatory series, their highest lag, and their coefficients (k x series, lag after lag). */
    public MtsData xt;
    String note;
    public int m;
    public double[][] beta, betaSe, alpha;
    int rank;
    double[][] wt;
    double[] wmean;
    boolean ecmConst;
    int[] order, sorder, kdx;
    int[][] scms;

    MtsModel(String kind, String title, MtsData data, Layout l) { this.kind = kind; this.title = title; this.data = data; layout = l; p = l.p; q = l.q; constant = l.constant; }

    void finish(double[][] c, double[][] s, double[][] e, double[][] sig) { finish(c, s, e, sig, layout.free, layout.terms(data.names)); }

    void finish(double[][] c, double[][] s, double[][] e, double[][] sig, boolean[][] f, String[] t) {
        coef = c; se = s; residuals = e; Sigma = sig; free = f; terms = t;
        int k = data.k(), h = 0;
        if (kind.startsWith("ECM")) {
            alpha = La.t(Arrays.copyOf(c, rank));
            if (ecmConst) Ph0 = c[rank].clone();
            Phi = p > 1 ? La.t(Arrays.copyOfRange(c, rank + (ecmConst ? 1 : 0), c.length)) : null;
            return;
        }
        if (constant) { Ph0 = c[0].clone(); h = 1; }
        if (kind.equals("REGTS")) { beta = La.t(Arrays.copyOfRange(c, 0, c.length - k * p)); if (p > 0) Phi = La.t(Arrays.copyOfRange(c, c.length - k * p, c.length)); return; }
        lead = layout.leadMatrix(c);
        if (layout.p > 0) Phi = La.t(Arrays.copyOfRange(c, layout.rowAr, layout.rowAr + k * layout.p));
        if (layout.q > 0) Theta = La.t(Arrays.copyOfRange(c, layout.rowMa, layout.rowMa + k * layout.q));
        if (kind.equals("VARX")) beta = La.t(Arrays.copyOfRange(c, layout.rows, c.length));
    }

    void criteria(int np, double n) {
        npar = np;
        double d = La.logdet(Sigma);
        aic = d + 2 * np / n; bic = d + Math.log(n) * np / n; hq = d + 2 * Math.log(Math.log(n)) * np / n;
    }

    static int count(boolean[][] f) { int n = 0; for (boolean[] r : f) for (boolean b : r) if (b) n++; return n; }

    /** Seasonal AR matrices of a seasonal VARMA model (k x kP). */
    public double[][] seasonalPhi() { return layout.sp == 0 ? null : La.t(Arrays.copyOfRange(coef, layout.rowSar, layout.rowSar + layout.k * layout.sp)); }
    /** Seasonal MA matrices of a seasonal VARMA model (k x kQ). */
    public double[][] seasonalTheta() { return layout.sq == 0 ? null : La.t(Arrays.copyOfRange(coef, layout.rowSma, layout.rowSma + layout.k * layout.sq)); }

    /** The residuals as a data set, with their dates. */
    public MtsData residualData() { return new MtsData(residuals, data.names, Arrays.copyOfRange(data.time, data.T() - residuals.length, data.T())); }

    // ------------------------------------------------------------------ report

    /** Prints coefficients, standard deviations, p-values and t-values, the residual covariance matrix and the criteria. */
    public MtsModel summary() { System.out.println(text()); return this; }

    String text() {
        int k = data.k();
        String[] nm = data.names;
        StringBuilder o = new StringBuilder(Out.title(title)).append('\n');
        o.append(Out.kv("series", String.join(", ", nm))).append('\n');
        if (xt != null) o.append(Out.kv("explained by", String.join(", ", xt.names))).append('\n');
        if (kdx != null) o.append(Out.kv("Kronecker index", Arrays.toString(kdx))).append('\n');
        if (scms != null) o.append(Out.kv("components (p,q)", Arrays.deepToString(scms))).append('\n');
        if (kind.startsWith("ECM")) o.append(Out.kv("VAR order", String.valueOf(p), "cointegration", "rank " + rank)).append('\n');
        o.append(Out.kv("sample", residuals.length + " residuals from " + data.T() + " rows (" + MtsData.tm(data.time[0]) + " to " + MtsData.tm(data.time[data.T() - 1]) + ")")).append('\n');
        o.append(Out.kv("log-likelihood", Out.f(logLik, 3) + (exact ? " (exact)" : ""), "coefficients", count(free) + (betaSe != null ? (k - rank) * rank : 0) + " estimated")).append('\n');
        o.append(Out.kv("AIC", Out.f(aic, 4), "BIC", Out.f(bic, 4))).append('\n');
        o.append(Out.kv("HQ", Out.f(hq, 4), "det(Sigma)", String.format(Locale.US, "%.5g", Math.exp(La.logdet(Sigma))))).append('\n');
        o.append(Out.section("Model")).append('\n').append(equation()).append('\n');
        o.append(Out.section("Coefficients")).append('\n').append(cells(terms, coef, se, free));
        if (lead != null) o.append(Out.section("Same-period matrix (left-hand side)")).append('\n').append(MtsTable.matrix(nm, nm, lead, 4));
        if (kind.startsWith("ECM") && beta != null) {
            String[] w = new String[rank];
            for (int i = 0; i < rank; i++) w[i] = "w" + (i + 1);
            boolean[][] f = new boolean[k][rank];
            for (int i = 0; i < k; i++) for (int j = 0; j < rank; j++) f[i][j] = betaSe == null || i >= rank;
            o.append(Out.section("Cointegrating vectors (beta)")).append('\n');
            if (betaSe == null) o.append(MtsTable.matrix(nm, w, beta, 4));
            else {
                String[][] r = new String[k][1 + 2 * rank];
                String[] h = new String[1 + 2 * rank];
                h[0] = "";
                boolean[] right = new boolean[h.length];
                Arrays.fill(right, 1, h.length, true);
                for (int j = 0; j < rank; j++) { h[1 + 2 * j] = w[j]; h[2 + 2 * j] = "(std.dev.)"; }
                for (int i = 0; i < k; i++) { r[i][0] = nm[i]; for (int j = 0; j < rank; j++) { r[i][1 + 2 * j] = Out.f(beta[i][j], 4); r[i][2 + 2 * j] = f[i][j] ? "(" + Out.f(betaSe[i][j], 4) + ")" : "fixed"; } }
                o.append(Out.block(h, r, right, 1));
            }
        }
        o.append(Out.section("Residual covariance matrix")).append('\n').append(MtsTable.matrix(nm, nm, Sigma, 5));
        o.append(Out.section("Residual correlations")).append('\n').append(MtsTable.matrix(nm, nm, La.cov2cor(Sigma), 4));
        String read = reading();
        if (!read.isEmpty()) o.append(Out.reading(read)).append('\n');
        return Out.fit(o.append(Out.end()));
    }

    private String equation() {
        StringBuilder e = new StringBuilder();
        switch (kind) {
            case "ECM1", "ECM" -> { e.append("d.z(t) = alpha w(t-1)"); if (ecmConst) e.append(" + c"); if (p > 1) e.append(" + lags of d.z"); e.append(" + a(t),   w = beta'z"); if (!ecmConst) e.append(kind.equals("ECM1") ? " less its mean" : ""); }
            case "REGTS" -> e.append("z(t) = c + B x(t) + u(t),   u(t) = lags of u + a(t)");
            default -> {
                e.append(lead != null ? "P z(t) = " : "z(t) = ").append(constant ? "c + " : "");
                if (layout.p + layout.sp > 0) e.append("AR terms + ");
                if (kind.equals("VARX")) e.append("terms in x + ");
                e.append(lead != null ? "P a(t)" : "a(t)");
                if (layout.q + layout.sq > 0) e.append(" - MA terms;  a.name(t-l) is the MA coefficient on past residuals");
                if (order != null && order[1] + sorder[1] > 0) e.append("\nz is differenced: d = ").append(order[1]).append(", seasonal D = ").append(sorder[1]);
            }
        }
        return e.append("\neach cell: coefficient, (standard deviation), {p-value}, [t-value]").toString();
    }

    private String cells(String[] rn, double[][] c, double[][] s, boolean[][] f) {
        int k = c[0].length;
        String[] head = new String[k + 2];
        head[0] = ""; head[1] = "";
        for (int j = 0; j < k; j++) head[j + 2] = Stats.shorten(data.names[j], 16);
        boolean[] right = new boolean[k + 2];
        Arrays.fill(right, 2, k + 2, true);
        List<String[]> rows = new ArrayList<>();
        for (int i = 0; i < rn.length; i++) {
            boolean any = false;
            for (boolean b : f[i]) any |= b;
            if (!any) continue;
            if (!rows.isEmpty()) { String[] gap = new String[k + 2]; Arrays.fill(gap, ""); gap[1] = "|"; rows.add(gap); }
            String[][] cell = new String[4][k + 2];
            for (int r = 0; r < 4; r++) { cell[r][0] = r == 0 ? rn[i] : ""; cell[r][1] = "|"; }
            for (int j = 0; j < k; j++) {
                double t = c[i][j] / s[i][j];
                cell[0][j + 2] = f[i][j] ? Out.f(c[i][j], 4) + " " : ". ";
                cell[1][j + 2] = f[i][j] ? "(" + Out.f(s[i][j], 4) + ")" : "";
                cell[2][j + 2] = f[i][j] ? "{" + (Double.isNaN(t) ? "-" : Out.f(La.normp(t), 4)) + "}" : "";
                cell[3][j + 2] = f[i][j] ? "[" + Out.f(t, 3) + "]" : "";
            }
            rows.addAll(Arrays.asList(cell));
        }
        return Out.block(head, rows.toArray(new String[0][]), right, 2);
    }

    private String reading() {
        StringBuilder r = new StringBuilder();
        if (kind.startsWith("ECM")) {
            for (int j = 0; j < rank; j++) {
                List<String> s = new ArrayList<>();
                for (int i = 0; i < data.k(); i++) if (free[j][i] && Math.abs(coef[j][i] / se[j][i]) > 1.96) s.add(data.names[i]);
                r.append(r.length() > 0 ? "\n" : "").append(s.isEmpty() ? "No series responds significantly to w" + (j + 1) + "." : "Series that respond to a gap in w" + (j + 1) + " (5%): " + String.join(", ", s) + ".");
            }
        } else if (!kind.equals("REGTS")) {
            Layout.Red d = layout.reduce(Arrays.copyOf(coef, layout.rows));
            double a = Space.spectral(Layout.dense(d.ar, layout.arLags, layout.k)), b = Space.spectral(Layout.dense(d.ma, layout.maLags, layout.k));
            if (layout.arLags.length > 0) r.append("Largest AR root modulus ").append(Out.f(a, 4)).append(a < 1 ? ": the model is stationary." : ": the model is NOT stationary. Check for unit roots and cointegration.");
            if (layout.maLags.length > 0) r.append(r.length() > 0 ? "\n" : "").append("Largest MA root modulus ").append(Out.f(b, 4)).append(b > 0.995 && b < 1.0001 ? ": a unit root in the MA part. The series were differenced once too often, or the model has more terms than the data need. The standard deviations are not reliable." : b < 1 ? ": the model is invertible." + (b > 0.97 ? " It is close to 1, which can be a sign of overdifferencing." : "") : ": the model is NOT invertible.");
        }
        if (note != null) r.append(r.length() > 0 ? "\n" : "").append(note);
        if (!converged) r.append(r.length() > 0 ? "\n" : "").append("The search stopped before it reached a clear maximum. Try a smaller model.");
        boolean bad = false;
        for (int i = 0; i < se.length; i++) for (int j = 0; j < se[0].length; j++) bad |= free[i][j] && Double.isNaN(se[i][j]);
        if (bad && r.indexOf("unit root in the MA") < 0) r.append(r.length() > 0 ? "\n" : "").append("Some standard deviations could not be computed: the likelihood is flat in these directions, so the model has too many coefficients.");
        return r.toString();
    }

    /** One row per estimated coefficient: equation, term, estimate, std.dev., t, p. */
    public Table table() {
        MtsTable t = new MtsTable(title).head("equation", "term", "estimate", "std.dev.", "t", "p");
        for (int j = 0; j < data.k(); j++) for (int i = 0; i < terms.length; i++) if (free[i][j]) t.row(data.names[j], terms[i], coef[i][j], se[i][j], coef[i][j] / se[i][j], La.normp(coef[i][j] / se[i][j]));
        return t.table();
    }

    // ------------------------------------------------------------------ next steps

    /** Removes coefficients whose |t| is below the threshold and estimates the rest again. */
    public MtsModel refine(double thres) { return Estim.refine(this, thres); }

    /** Estimates again by exact instead of conditional maximum likelihood (VAR, VMA, VARMA and the structural forms). */
    public MtsModel exact() { return Estim.exact(this); }

    /** Model checking: residual cross-correlations and Ljung-Box statistics, printed and drawn. adj is the number of AR and MA coefficients. */
    public MtsTable diagnose(int lags, int adj) { return Checks.diagnose(this, lags, adj); }
    public MtsTable diagnose() {
        int ma = 0;
        for (int i = 0; i < terms.length; i++) if (!terms[i].equals("CONST") && !(layout.lead && i >= layout.rowLead && i < layout.rowAr)) for (boolean b : free[i]) if (b) ma++;
        return diagnose(24, kind.equals("VARX") || kind.equals("REGTS") ? 0 : ma);
    }

    /** The model written as z(t) = c + sum A z(t-l) + a(t) - sum M a(t-l) for the series themselves, differences undone. */
    record Levels(double[] c, double[][][] ar, double[][][] ma) {}

    Levels levels() {
        int k = data.k();
        if (kind.startsWith("ECM")) {
            Estim.need(beta != null, "the cointegrating vectors are not known to the model. Give beta (one row per series) instead of the series w.");
            double[][][] a = new double[Math.max(1, p)][k][k], g = La.blocks(Phi, k);
            a[0] = La.add(La.eye(k), La.mul(alpha, La.t(beta)));
            for (int l = 0; l < g.length; l++) { a[l] = La.add(a[l], g[l]); a[l + 1] = La.sub(a[l + 1], g[l]); }
            double[] c = ecmConst ? Ph0.clone() : La.mul(alpha, wmean);
            if (!ecmConst) for (int i = 0; i < k; i++) c[i] = -c[i];
            return new Levels(c, a, new double[0][][]);
        }
        if (kind.equals("REGTS")) return new Levels(new double[k], La.blocks(Phi, k), new double[0][][]);
        Layout.Red d = layout.reduce(Arrays.copyOf(coef, layout.rows));
        double[][][] a = Layout.dense(d.ar, layout.arLags, k), b = Layout.dense(d.ma, layout.maLags, k);
        if (order != null) {
            for (int i = 0; i < order[1]; i++) a = undiff(a, 1, k);
            if (sorder[1] == 1) a = undiff(a, layout.s, k);
        }
        return new Levels(d.c, a, b);
    }

    /** (I - sum A B^l)(1 - B^s) written as AR matrices. */
    private static double[][][] undiff(double[][][] a, int s, int k) {
        double[][][] r = new double[a.length + s][k][k];
        for (int l = 0; l < a.length; l++) { r[l] = La.add(r[l], a[l]); r[l + s] = La.sub(r[l + s], a[l]); }
        r[s - 1] = La.add(r[s - 1], La.eye(k));
        return r;
    }

    static double[][][] psi(double[][][] ar, double[][][] ma, int k, int lags) {
        double[][][] w = new double[lags + 1][][];
        w[0] = La.eye(k);
        for (int i = 1; i <= lags; i++) {
            w[i] = i <= ma.length ? La.scale(ma[i - 1], -1) : new double[k][k];
            for (int j = 1; j <= Math.min(i, ar.length); j++) w[i] = La.add(w[i], La.mul(ar[j - 1], w[i - j]));
        }
        return w;
    }

    /** Psi weights 0..lags: the effect of a unit residual after each number of periods, [period][series][residual]. */
    public double[][][] psi(int lags) { Levels l = levels(); return psi(l.ar, l.ma, data.k(), lags); }

    /** Pi weights 1..lags of the infinite AR form: z(t) = c + pi1 z(t-1) + ... + a(t); entry 0 is the identity matrix. */
    public double[][][] pi(int lags) {
        Levels l = levels();
        double[][][] w = psi(l.ma, l.ar, data.k(), lags);
        for (int i = 1; i < w.length; i++) w[i] = La.scale(w[i], -1);
        return w;
    }

    /** Impulse responses [period][series][shock]; orth = true uses the Cholesky factor of the residual covariance matrix. */
    public double[][][] irfValues(int h, boolean orth) {
        double[][][] w = psi(h);
        if (!orth) return w;
        double[][] c = La.cholOrFail(Sigma, "residual covariance matrix");
        for (int i = 0; i <= h; i++) w[i] = La.mul(w[i], c);
        return w;
    }

    /** Impulse responses to orthogonal shocks (Cholesky, in the order of the series), for h periods. */
    public MtsTable irf(int h) { return irf(h, true); }
    public MtsTable irf(int h, boolean orth) { return MtsCharts.irfTable(title, data.names, data.names, irfValues(h, orth), orth); }

    /** Forecast error variance decomposition for horizons 1..h, in percent. */
    public MtsTable fevd(int h) { return Checks.fevd(data.names, psi(h - 1), Sigma); }

    /** Forecasts of the next h periods with standard errors. */
    public MtsTable forecast(int h) { return forecast(h, data.T(), null); }

    /** Forecasts from row orig (counted from 1); the actual values, where they exist, are shown next to them. */
    public MtsTable forecast(int h, int orig) { return forecast(h, orig, null); }

    /** Forecasts of a model with explanatory series: newx holds their next h values, one row per period. */
    public MtsTable forecast(int h, double[][] newx) { return forecast(h, data.T(), newx); }

    MtsTable forecast(int h, int orig, double[][] newx) {
        int k = data.k(), n = data.T();
        Estim.need(h >= 1, "the forecast horizon must be at least 1.");
        Levels lv = levels();
        Estim.need(orig > lv.ar.length && orig <= n, "the forecast origin must lie between " + (lv.ar.length + 1) + " and " + n + ".");
        double[][] z = new double[orig + h][], a = new double[orig + h][k], det = new double[orig + h][k];
        int off = n - residuals.length;
        for (int t = off; t < orig; t++) a[t] = residuals[t - off];
        for (int t = 0; t < orig; t++) z[t] = data.x[t].clone();
        if (xt != null) {
            Estim.need(newx != null || orig + h <= n, "give the next " + h + " values of the explanatory series: forecast(" + h + ", newx), one row per period.");
            Estim.need(newx == null || newx.length >= h && newx[0].length == xt.k(), "newx must have " + h + " rows and " + xt.k() + " columns.");
            double[][] xx = new double[orig + h][];
            for (int t = 0; t < orig + h; t++) xx[t] = newx != null && t >= orig ? newx[t - orig] : xt.x[t];
            for (int t = 0; t < orig + h; t++) for (int i = 0; i < k; i++) {
                double s = 0;
                if (kind.equals("REGTS")) { int c = constant ? 1 : 0; s = constant ? beta[i][0] : 0; for (int j = 0; j < xt.k(); j++) s += beta[i][c + j] * xx[t][j]; }
                else for (int l = 0; l <= m && t - l >= 0; l++) for (int j = 0; j < xt.k(); j++) s += beta[i][l * xt.k() + j] * xx[t - l][j];
                det[t][i] = s;
            }
        }
        boolean reg = kind.equals("REGTS");
        if (reg) for (int t = 0; t < orig; t++) for (int i = 0; i < k; i++) z[t][i] -= det[t][i];
        for (int t = orig; t < orig + h; t++) {
            z[t] = lv.c.clone();
            if (!reg) for (int i = 0; i < k; i++) z[t][i] += det[t][i];
            for (int l = 0; l < lv.ar.length; l++) { double[] v = La.mul(lv.ar[l], z[t - l - 1]); for (int i = 0; i < k; i++) z[t][i] += v[i]; }
            for (int l = 0; l < lv.ma.length; l++) if (t - l - 1 < orig) { double[] v = La.mul(lv.ma[l], a[t - l - 1]); for (int i = 0; i < k; i++) z[t][i] -= v[i]; }
        }
        double[][] pred = new double[h][k], sd = new double[h][k], rm = kind.equals("VAR") ? new double[h][k] : null, s = new double[k][k];
        double[][][] w = psi(lv.ar, lv.ma, k, h);
        for (int i = 0; i < h; i++) {
            s = La.add(s, La.mul(La.mul(w[i], Sigma), La.t(w[i])));
            for (int j = 0; j < k; j++) { pred[i][j] = z[orig + i][j] + (reg ? det[orig + i][j] : 0); sd[i][j] = Math.sqrt(s[j][j]); }
            if (rm != null) { double[][] om = estimationError(w, i + 1); for (int j = 0; j < k; j++) rm[i][j] = Math.sqrt(s[j][j] + om[j][j]); }
        }
        double[] tm = MtsCharts.future(data.time, orig, h);
        MtsTable t = new MtsTable("Forecasts of the " + title.replace(" model", "")).fact("origin", "row " + orig + " (" + MtsData.tm(data.time[orig - 1]) + ")");
        List<String> hd = new ArrayList<>(List.of("time", "step"));
        for (String v : data.names) { hd.add(v); if (orig < n) { hd.add("actual " + v); hd.add("error " + v); } hd.add("se " + v); if (rm != null) hd.add("rmse " + v); }
        t.head(uniq(hd));
        for (int i = 0; i < h; i++) {
            List<Object> r = new ArrayList<>(List.of(MtsData.tm(tm[i]), i + 1));
            for (int j = 0; j < k; j++) {
                r.add(pred[i][j]);
                if (orig < n) { double act = orig + i < n ? data.x[orig + i][j] : Double.NaN; r.add(act); r.add(act - pred[i][j]); }
                r.add(sd[i][j]);
                if (rm != null) r.add(rm[i][j]);
            }
            t.row(r.toArray());
        }
        t.put("pred", pred).put("se", sd);
        if (rm != null) { t.put("rmse", rm); t.read("rmse adds the uncertainty of the estimated coefficients to the standard error."); }
        t.chart = () -> MtsCharts.fan(title, data, orig, tm, pred, sd);
        return t;
    }

    static String[] uniq(List<String> h) {
        Map<String, Integer> n = new HashMap<>();
        String[] r = new String[h.size()];
        String cur = "";
        for (int i = 0; i < r.length; i++) {
            String s = h.get(i);
            int c = n.merge(s, 1, Integer::sum);
            r[i] = c == 1 ? s : s + "." + c;
        }
        return r;
    }

    /** The part of the forecast error covariance that comes from estimating the coefficients of a VAR (Luetkepohl, 2005, section 3.5). */
    private double[][] estimationError(double[][][] w, int h) {
        int k = data.k(), c = constant ? 1 : 0, d = c + k * layout.p, n = data.T();
        double[][] x = Estim.lagged(data.x, layout.p, constant, layout.p), g = La.scale(La.cross(x, x), 1.0 / x.length), gi = La.invSpd(g), b = new double[d][d];
        if (constant) b[0][0] = 1;
        for (int i = 0; i < k && layout.p > 0; i++) for (int j = 0; j < d; j++) b[c + i][j] = coef[j][i];
        for (int i = k; i < k * layout.p; i++) b[c + i][c + i - k] = 1;
        double[][][] pw = new double[h][][];
        pw[0] = La.eye(d);
        for (int i = 1; i < h; i++) pw[i] = La.mul(pw[i - 1], b);
        double[][] o = new double[k][k];
        for (int i = 0; i < h; i++) for (int j = 0; j < h; j++) {
            double tr = La.trace(La.mul(La.mul(La.t(pw[h - 1 - i]), gi), La.mul(pw[h - 1 - j], g)));
            o = La.add(o, La.scale(La.mul(La.mul(w[i], Sigma), La.t(w[j])), tr / n));
        }
        return o;
    }

    @Override public String toString() { return String.format(Locale.US, "%s of %s: %d coefficients, AIC %.4f, BIC %.4f (type .summary() for details)", title, String.join(", ", data.names), npar, aic, bic); }
}
