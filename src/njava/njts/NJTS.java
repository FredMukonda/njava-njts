package njava.njts;

import java.util.*;
import njava.Plot;

/**
 * Multivariate time series analysis. The functions carry the names of the R package MTS, so that commands written for it can be
 * used here with few changes: {@code VAR(z, 2)}, {@code refVAR(m, 1.96)}, {@code MTSdiag(m)}. Each function computes, prints its
 * report and returns the result; {@code quiet(true)} switches the printing off. {@code guide()} lists the functions.
 */
public final class NJTS {
    private NJTS() {}

    private static boolean quiet;
    /** Switches the reports off (true) or on (false). */
    public static void quiet(boolean q) { quiet = q; }

    private static MtsModel out(MtsModel m) { if (!quiet) m.summary(); return m; }
    private static MtsTable out(MtsTable t) { if (!quiet) t.show(); return t; }
    private static MtsVol out(MtsVol v) { if (!quiet) v.summary(); return v; }
    private static ArimaFit out(ArimaFit f) { if (!quiet) f.summary(); return f; }
    private static MtsData one(String n, double[] y) { return new MtsData(ArimaFit.col(y), new String[]{n}, null); }

    // ------------------------------------------------------------------ data

    /** Draws the series, one panel each. */
    public static Plot.Figure MTSplot(MtsData z) { return z.plot(); }
    /** Changes from one period to the next. */
    public static MtsData diffM(MtsData z) { return z.diff(); }
    /** Changes over d periods, for example 12 for monthly data. */
    public static MtsData diffM(MtsData z, int d) { return z.diff(d); }

    // ------------------------------------------------------------------ dependence and order

    /** Cross-correlation matrices for 12 lags with their tests. */
    public static MtsTable ccm(MtsData z) { return ccm(z, 12); }
    public static MtsTable ccm(MtsData z, int lags) { return out(Checks.ccm(z, lags)); }
    /** Multivariate Ljung-Box statistics Q(1) to Q(lag); adj is the number of coefficients of the model behind the residuals. */
    public static MtsTable mq(MtsData z, int lag) { return mq(z, lag, 0); }
    public static MtsTable mq(MtsData z, int lag, int adj) { return out(Checks.mq(z, lag, adj)); }
    /** AIC, BIC, HQ and M statistics for VAR orders 0 to maxp, all on the same rows. */
    public static MtsTable VARorder(MtsData z) { return VARorder(z, 13); }
    public static MtsTable VARorder(MtsData z, int maxp) { return out(Checks.varOrder(z, maxp, true)); }
    /** The same with all rows that each order allows. */
    public static MtsTable VARorderI(MtsData z) { return VARorderI(z, 13); }
    public static MtsTable VARorderI(MtsData z, int maxp) { return out(Checks.varOrder(z, maxp, false)); }
    /** Order of a VMA model. */
    public static MtsTable VMAorder(MtsData z) { return VMAorder(z, 20); }
    public static MtsTable VMAorder(MtsData z, int lag) { return out(Checks.vmaOrder(z, lag)); }
    /** Orders of a VARX model: lags of z up to maxp and of x up to maxm. */
    public static MtsTable VARXorder(MtsData z, MtsData x, int maxp, int maxm) { return out(Checks.varxOrder(z, x, maxp, maxm)); }
    /** Extended cross-correlation matrices, to find the orders of a VARMA model. */
    public static MtsTable Eccm(MtsData z) { return Eccm(z, 5, 6); }
    public static MtsTable Eccm(MtsData z, int maxp, int maxq) { return out(Structure.eccm(z, maxp, maxq)); }

    // ------------------------------------------------------------------ VAR

    /** VAR(p) with a constant, by least squares. */
    public static MtsModel VAR(MtsData z, int p) { return VAR(z, p, true); }
    public static MtsModel VAR(MtsData z, int p, boolean includeMean) { return out(Estim.var(z, p, includeMean, null)); }
    /** fixed has one row per term (constant first) and one column per equation: 1 = estimate, 0 = leave out. */
    public static MtsModel VAR(MtsData z, int p, boolean includeMean, int[][] fixed) { return out(Estim.var(z, p, includeMean, Tools.mask(fixed))); }
    /** VAR with chosen lags only. */
    public static MtsModel VARs(MtsData z, int... lags) { int m = Arrays.stream(lags).max().orElse(0); return out(Estim.var(z, m, true, Tools.onlyLags(z.k(), lags, m, true))); }
    /** Drops coefficients until all |t| in every equation reach the threshold. */
    public static MtsModel refVAR(MtsModel m, double thres) { return ref(m, thres, "VAR"); }
    /** Joint test that the coefficients with |t| below the threshold are zero. */
    public static MtsTable VARchi(MtsData z, int p, double thres) { return out(Checks.varChi(z, p, true, thres)); }
    /** Does the past of some series help to predict the others? */
    public static MtsTable GrangerTest(MtsData z, int p, String... causes) { return out(Checks.granger(z, p, causes, true)); }
    /** Bayesian VAR: prior precision C of the coefficients, prior scale V0 of the covariance matrix with n0 = 5. */
    public static MtsModel BVAR(MtsData z, int p, double[][] C, double[][] V0) { return BVAR(z, p, C, V0, 5, null, true); }
    public static MtsModel BVAR(MtsData z, int p, double[][] C, double[][] V0, double n0, double[][] Phi0, boolean includeMean) { return out(Tools.bvar(z, p, C, V0, n0, Phi0, includeMean)); }

    private static MtsModel ref(MtsModel m, double thres, String... kinds) {
        for (String k : kinds) if (m.kind.equals(k)) return out(m.refine(thres));
        throw new IllegalArgumentException("NJTS: this function is for " + String.join(" or ", kinds) + " models; the model given is a " + m.title + ". m.refine(" + thres + ") works for every model.");
    }

    // ------------------------------------------------------------------ VMA and VARMA

    /** VMA(q) by conditional maximum likelihood. */
    public static MtsModel VMA(MtsData z, int q) { return VMA(z, q, true); }
    public static MtsModel VMA(MtsData z, int q, boolean includeMean) { return out(Estim.varma(z, new Layout(z.k(), includeMean, false, 0, q), "VMA", "VMA(" + q + ") model", null, null)); }
    /** The same as VMA; MTS keeps a C++ version under this name. */
    public static MtsModel VMACpp(MtsData z, int q) { return VMA(z, q); }
    /** VMA(q) by exact maximum likelihood. */
    public static MtsModel VMAe(MtsData z, int q) { return VMAe(z, q, true); }
    public static MtsModel VMAe(MtsData z, int q, boolean includeMean) { return out(Estim.varma(z, new Layout(z.k(), includeMean, false, 0, q), "VMA", "VMA(" + q + ") model", null, null).exact()); }
    /** VMA with chosen lags only. */
    public static MtsModel VMAs(MtsData z, int... lags) {
        int q = Arrays.stream(lags).max().orElse(0);
        Layout l = new Layout(z.k(), true, false, 0, q);
        l.free = Tools.onlyLags(z.k(), lags, q, true);
        return out(Estim.varma(z, l, "VMA", "VMA model, lags " + Arrays.toString(lags).replaceAll("[\\[\\]]", ""), null, null));
    }
    public static MtsModel refVMA(MtsModel m, double thres) { return ref(m, thres, "VMA"); }
    public static MtsModel refVMAe(MtsModel m, double thres) { return ref(m, thres, "VMA"); }
    public static MtsModel refVMAs(MtsModel m, double thres) { return ref(m, thres, "VMA"); }
    /** VARMA(p,q) by conditional maximum likelihood; m.exact() goes on to the exact likelihood. */
    public static MtsModel VARMA(MtsData z, int p, int q) { return VARMA(z, p, q, true); }
    public static MtsModel VARMA(MtsData z, int p, int q, boolean includeMean) { return out(Estim.varma(z, new Layout(z.k(), includeMean, false, p, q), "VARMA", "VARMA(" + p + "," + q + ") model", null, null)); }
    /** fixed: one row per term (constant, AR, MA) and one column per equation; 1 = estimate, 0 = leave out. */
    public static MtsModel VARMA(MtsData z, int p, int q, boolean includeMean, int[][] fixed) {
        Layout l = new Layout(z.k(), includeMean, false, p, q);
        l.free = Estim.shape(Tools.mask(fixed), l.rows, z.k());
        return out(Estim.varma(z, l, "VARMA", "VARMA(" + p + "," + q + ") model", null, null));
    }
    public static MtsModel VARMACpp(MtsData z, int p, int q) { return VARMA(z, p, q); }
    public static MtsModel refVARMA(MtsModel m, double thres) { return ref(m, thres, "VARMA"); }
    /** Seasonal VARMA: orders {p, d, q}, seasonal orders {P, D, Q} and the length s of the season. */
    public static MtsModel sVARMA(MtsData z, int[] order, int[] sorder, int s) { return sVARMA(z, order, sorder, s, true, false); }
    /** swap = true puts the seasonal polynomials first. */
    public static MtsModel sVARMA(MtsData z, int[] order, int[] sorder, int s, boolean includeMean, boolean swap) { return out(Estim.svarma(z, order, sorder, s, includeMean, swap, null, null)); }
    public static MtsModel sVARMACpp(MtsData z, int[] order, int[] sorder, int s) { return sVARMA(z, order, sorder, s); }
    public static MtsModel refsVARMA(MtsModel m, double thres) { return out(m.refine(thres)); }

    // ------------------------------------------------------------------ structural specification

    /** Finds the Kronecker indices, using plag lags of the past. */
    public static MtsTable Kronid(MtsData z) { return Kronid(z, 5, 0.05); }
    public static MtsTable Kronid(MtsData z, int plag) { return Kronid(z, plag, 0.05); }
    public static MtsTable Kronid(MtsData z, int plag, double crit) { return out(Structure.kronid(z, plag, crit)); }
    /** Shows which coefficients a set of Kronecker indices leaves free. */
    public static MtsTable Kronspec(int... kdx) { String[] n = new String[kdx.length]; for (int i = 0; i < n.length; i++) n[i] = "z" + (i + 1); return out(Structure.spec("Kronecker indices " + Arrays.toString(kdx), Structure.kronLayout(kdx, false), n)); }
    /** VARMA model with these Kronecker indices. */
    public static MtsModel Kronfit(MtsData z, int... kdx) { return out(Structure.kronfit(z, kdx, true)); }
    public static MtsModel refKronfit(MtsModel m, double thres) { return ref(m, thres, "KRON"); }
    /** First step of scalar component analysis: the overall order. */
    public static MtsTable SCMid(MtsData z) { return SCMid(z, 5, 5); }
    public static MtsTable SCMid(MtsData z, int maxp, int maxq) { return out(Structure.scmid(z, maxp, maxq, 0, 0.05)); }
    /** Second step: the order of each component and the transformation matrix. */
    public static MtsTable SCMid2(MtsData z, int maxp, int maxq) { return SCMid2(z, maxp, maxq, 0.05); }
    public static MtsTable SCMid2(MtsData z, int maxp, int maxq, double crit) { return out(Structure.scmid2(z, maxp, maxq, 0, crit)); }
    /** Shows which coefficients a set of scalar components leaves free; Tdx names the unit coefficient of each component. */
    public static MtsTable SCMmod(int[][] order, int[] Tdx) { String[] n = new String[Tdx.length]; for (int i = 0; i < n.length; i++) n[i] = "z" + (i + 1); return out(Structure.spec("Scalar components " + Arrays.deepToString(order), Structure.scmLayout(order, Tdx, false), n)); }
    /** VARMA model with these scalar components: one pair {p, q} per component. */
    public static MtsModel SCMfit(MtsData z, int[][] scms, int[] Tdx) { return SCMfit(z, scms, Tdx, true); }
    public static MtsModel SCMfit(MtsData z, int[][] scms, int[] Tdx, boolean includeMean) { return out(Structure.scmfit(z, scms, Tdx, includeMean)); }
    public static MtsModel refSCMfit(MtsModel m, double thres) { return ref(m, thres, "SCM"); }

    // ------------------------------------------------------------------ unit roots and cointegration

    /** Dickey-Fuller tests with a number of lagged changes (-1: chosen by AIC); type "n", "c" or "ct". */
    public static MtsTable adfTest(MtsData z, int lags, String type) { return out(Coint.adf(z, lags, type)); }
    public static MtsTable adfTest(double[] y, int lags, String type) { return adfTest(one("y", y), lags, type); }
    /** Phillips-Perron tests with a constant. */
    public static MtsTable urppTest(MtsData z) { return urppTest(z, "c"); }
    public static MtsTable urppTest(MtsData z, String type) { return out(Coint.pp(z, type, -1)); }
    public static MtsTable urppTest(double[] y) { return urppTest(one("y", y)); }
    /** Johansen's cointegration test. K is the order of the VAR in levels; type "none" (linear trend in the data), "const" or "trend". */
    public static MtsTable coTest(MtsData z, int K, String type) { return out(Coint.johansen(z, K, type)); }
    /** Error correction model with known cointegrating vectors: beta has one row per series. */
    public static MtsModel ECMvar1(MtsData z, int p, double[][] beta) { return ECMvar1(z, p, beta, true); }
    public static MtsModel ECMvar1(MtsData z, int p, double[][] beta, boolean includeConst) {
        Estim.need(beta.length == z.k(), "beta must have one row per series (" + z.k() + "). For given series w use ECMvar1(z, p, w) with w a data set.");
        return out(Estim.ecm1(z, p, La.mul(z.x, beta), beta, includeConst, null));
    }
    /** Error correction model with given cointegrated series w, one column each. */
    public static MtsModel ECMvar1(MtsData z, int p, MtsData w) { Estim.need(w.T() == z.T(), "w must have as many rows as z."); return out(Estim.ecm1(z, p, w.x, null, true, null)); }
    public static MtsModel refECMvar1(MtsModel m, double thres) { return ref(m, thres, "ECM1"); }
    /** Joint estimation of the error correction model and its cointegrating vectors, from starting values for beta. */
    public static MtsModel ECMvar(MtsData z, int p, double[][] beta) { return ECMvar(z, p, beta, true); }
    public static MtsModel ECMvar(MtsData z, int p, double[][] beta, boolean includeConst) { return out(Estim.ecm(z, p, beta, includeConst, null, null)); }
    public static MtsModel refECMvar(MtsModel m, double thres) { return ref(m, thres, "ECM"); }
    /** The first r cointegrating vectors of a Johansen test, one row per series. */
    public static double[][] relations(MtsTable test, int r) { double[][] a = test.get("alpha"); return La.cols(Arrays.copyOf(test.get("beta"), a.length), 0, r); }
    /** The VAR in levels that an error correction model implies: {constant}, then one matrix per lag. */
    public static double[][][] VARecm(MtsModel m) { MtsModel.Levels l = m.levels(); double[][][] r = new double[l.ar().length + 1][][]; r[0] = new double[][]{l.c()}; System.arraycopy(l.ar(), 0, r, 1, l.ar().length); return r; }

    // ------------------------------------------------------------------ explanatory series

    /** VARX model: p lags of z, and x with m lags. */
    public static MtsModel VARX(MtsData z, int p, MtsData x, int m) { return VARX(z, p, x, m, true); }
    public static MtsModel VARX(MtsData z, int p, MtsData x, int m, boolean includeMean) { return out(Estim.varx(z, p, x, m, includeMean, null)); }
    public static MtsModel refVARX(MtsModel m, double thres) { return ref(m, thres, "VARX"); }
    /** Regression of z on x whose errors follow a VAR(p). */
    public static MtsModel REGts(MtsData z, int p, MtsData x) { return REGts(z, p, x, true); }
    public static MtsModel REGts(MtsData z, int p, MtsData x, boolean includeMean) { return out(Estim.regts(z, p, x, includeMean, null, null)); }
    public static MtsModel refREGts(MtsModel m, double thres) { return ref(m, thres, "REGTS"); }
    /** Regression of several series on x by least squares. */
    public static MtsTable Mlm(MtsData y, MtsData x) { return Mlm(y, x, true); }
    public static MtsTable Mlm(MtsData y, MtsData x, boolean constant) { return out(Tools.mlm(y, x, constant)); }
    /** Responses of a VARX model to a unit change of each explanatory series. */
    public static MtsTable VARXirf(MtsModel m, int lag) { Estim.need(m.kind.equals("VARX"), "this function is for VARX models."); return show(MtsCharts.irfTable(m.title, m.data.names, m.xt.names, Tools.exoResponses(m, lag), false)); }

    // ------------------------------------------------------------------ transfer functions of one series

    /** Transfer function y = c + w0 x(t-b) + ... + ws x(t-b-s) + AR(p) noise. */
    public static ArimaFit tfm(double[] y, double[] x, int b, int s, int p) { return tfm1(y, x, new int[]{p, 0, 0}, new int[]{0, s, b}); }
    /** Noise ARIMA {p, d, q}; input orders {r, s, b}: denominator, numerator, delay. */
    public static ArimaFit tfm1(double[] y, double[] x, int[] orderN, int[] orderX) { return out(Transfer.fit("y", y, List.of(new Transfer.Input("x", x, orderX[0], orderX[1], orderX[2])), orderN, new int[3], 1)); }
    /** Two inputs and seasonal noise {P, D, Q} with season sea. */
    public static ArimaFit tfm2(double[] y, double[] x, double[] x2, int[] orderN, int[] orderS, int sea, int[] order1, int[] order2) { return out(Transfer.fit("y", y, inputs(x, x2, null, null, order1, order2), orderN, orderS, sea)); }
    /** The same with a trend ct and a cointegrated series wt as further regressors; each may be null. */
    public static ArimaFit tfm2(double[] y, double[] x, double[] x2, double[] ct, double[] wt, int[] orderN, int[] orderS, int sea, int[] order1, int[] order2) { return out(Transfer.fit("y", y, inputs(x, x2, ct, wt, order1, order2), orderN, orderS, sea)); }
    private static List<Transfer.Input> inputs(double[] x, double[] x2, double[] ct, double[] wt, int[] o1, int[] o2) {
        List<Transfer.Input> l = new ArrayList<>();
        l.add(new Transfer.Input("x", x, o1[0], o1[1], o1[2]));
        if (x2 != null) l.add(new Transfer.Input("x2", x2, o2[0], o2[1], o2[2]));
        if (ct != null) l.add(new Transfer.Input("ct", ct, 0, 0, 0));
        if (wt != null) l.add(new Transfer.Input("wt", wt, 0, 0, 0));
        return l;
    }
    /** Corner table, to choose the orders of a transfer function. */
    public static MtsTable Corner(double[] y, double[] x, int Nrow, int Ncol) { return out(Transfer.corner(y, x, Nrow, Ncol)); }
    public static MtsTable Corner(double[] y, double[] x) { return Corner(y, x, 11, 7); }
    /** ARIMA model of one series: orders {p, d, q}, seasonal {P, D, Q}, season s. */
    public static ArimaFit arima(double[] y, int[] order) { return arima(y, order, new int[3], 1); }
    public static ArimaFit arima(double[] y, int[] order, int[] seasonal, int s) { return out(ArimaFit.fit("y", y, order, seasonal, s, null, null, true, false)); }
    /** Out-of-sample forecasts of an ARIMA model for 1 to h steps, estimated again at every origin from row orig on. */
    public static MtsTable backtest(double[] y, int[] order, int orig, int h) { return backtest(y, order, new int[3], 1, orig, h, 1); }
    public static MtsTable backtest(double[] y, int[] order, int[] seasonal, int s, int orig, int h, int reest) { return out(Transfer.backtest("y", y, order, seasonal, s, orig, h, reest)); }
    /** One-step out-of-sample forecasts of a transfer function model with one or two inputs (x2 may be null). */
    public static MtsTable Btfm2(double[] y, double[] x, double[] x2, int[] orderN, int[] orderS, int sea, int[] order1, int[] order2, int orig) { return out(Transfer.backtest("y", y, inputs(x, x2, null, null, order1, order2), orderN, orderS, sea, orig)); }

    // ------------------------------------------------------------------ checking and using a model

    /** Tests and pictures of the residuals. The number of coefficients is taken off the degrees of freedom. */
    public static MtsTable MTSdiag(MtsModel m) { return show(m.diagnose()); }
    public static MtsTable MTSdiag(MtsModel m, int gof, int adj) { return show(m.diagnose(gof, adj)); }
    private static MtsTable show(MtsTable t) { out(t); if (!quiet) t.plot(); return t; }

    /** Forecasts of any model of this package, for h periods; orig is the last row used. */
    public static MtsTable VARpred(MtsModel m, int h) { return out(m.forecast(h)); }
    public static MtsTable VARpred(MtsModel m, int h, int orig) { return out(m.forecast(h, orig)); }
    public static MtsTable VMApred(MtsModel m, int h) { return out(m.forecast(h)); }
    public static MtsTable VARMApred(MtsModel m, int h) { return out(m.forecast(h)); }
    public static MtsTable VARMApred(MtsModel m, int h, int orig) { return out(m.forecast(h, orig)); }
    public static MtsTable sVARMApred(MtsModel m, int h) { return out(m.forecast(h)); }
    public static MtsTable sVARMApred(MtsModel m, int h, int orig) { return out(m.forecast(h, orig)); }
    public static MtsTable Kronpred(MtsModel m, int h) { return out(m.forecast(h)); }
    public static MtsTable Kronpred(MtsModel m, int h, int orig) { return out(m.forecast(h, orig)); }
    /** Forecasts with explanatory series: newx holds their next h values, one row per period. */
    public static MtsTable VARXpred(MtsModel m, double[][] newx, int h) { return out(m.forecast(h, newx)); }
    public static MtsTable REGtspred(MtsModel m, double[][] newx, int h) { return out(m.forecast(h, newx)); }

    /** Impulse responses to orthogonal shocks. */
    public static MtsTable VARirf(MtsModel m, int lag) { return VARMAirf(m, lag, true); }
    public static MtsTable VARirf(MtsModel m, int lag, boolean orth) { return VARMAirf(m, lag, orth); }
    public static MtsTable VARMAirf(MtsModel m, int lag) { return VARMAirf(m, lag, true); }
    public static MtsTable VARMAirf(MtsModel m, int lag, boolean orth) { return show(m.irf(lag, orth)); }
    /** From matrices: Phi and Theta have one block of k columns per lag; either may be null. */
    public static MtsTable VARMAirf(double[][] Phi, double[][] Theta, double[][] Sigma, int lag, boolean orth) {
        int k = Sigma.length;
        double[][][] w = MtsModel.psi(Tools.mats(Phi, k, "Phi"), Tools.mats(Theta, k, "Theta"), k, lag);
        if (orth) { double[][] c = La.cholOrFail(Sigma, "Sigma"); for (int i = 0; i <= lag; i++) w[i] = La.mul(w[i], c); }
        String[] n = new String[k];
        for (int i = 0; i < k; i++) n[i] = "z" + (i + 1);
        return show(MtsCharts.irfTable("given coefficients", n, n, w, orth));
    }
    /** Forecast error variance decomposition. */
    public static MtsTable FEVdec(MtsModel m, int lag) { return out(m.fevd(lag)); }
    /** Psi weights (moving average form), lags 0 to lag. */
    public static double[][][] PSIwgt(MtsModel m, int lag) { return m.psi(lag); }
    public static double[][][] VARpsi(MtsModel m, int lag) { return m.psi(lag); }
    /** Pi weights (autoregressive form), lags 0 to lag; entry 0 is the identity matrix. */
    public static double[][][] PIwgt(MtsModel m, int lag) { return m.pi(lag); }
    /** Autocovariances and cross-correlations that a model implies. */
    public static MtsTable VARMAcov(MtsModel m, int lag) { MtsModel.Levels l = m.levels(); return out(Checks.varmaCov(l.ar(), l.ma(), m.Sigma, lag)); }
    public static MtsTable VARMAcov(double[][] Phi, double[][] Theta, double[][] Sigma, int lag) { int k = Sigma.length; return out(Checks.varmaCov(Tools.mats(Phi, k, "Phi"), Tools.mats(Theta, k, "Theta"), Sigma, lag)); }
    /** Simulates a VARMA model; Phi and Theta have one block of k columns per lag, either may be null. */
    public static MtsData VARMAsim(int nobs, double[][] Phi, double[][] Theta, double[][] Sigma) { return VARMAsim(nobs, null, Phi, Theta, Sigma, 1); }
    public static MtsData VARMAsim(int nobs, double[] cnst, double[][] Phi, double[][] Theta, double[][] Sigma, long seed) { return Tools.simulate(nobs, cnst, Phi, Theta, Sigma, 200, seed); }
    /** Estimates the values of all series at a date where they are missing. */
    public static MtsTable Vmiss(MtsData z, MtsModel m, int tmiss) { return Vpmiss(z, m, tmiss, null); }
    /** Estimates some of the values at a date: mdx has 1 for observed and 0 for missing series. */
    public static MtsTable Vpmiss(MtsData z, MtsModel m, int tmiss, int[] mdx) {
        MtsModel.Levels l = m.levels();
        double[][][] pi = l.ma().length == 0 ? l.ar() : Arrays.copyOfRange(m.pi(60), 1, 61);
        double[] c = l.c();
        if (l.ma().length > 0) { double[][] a = La.eye(c.length); for (double[][] b : l.ma()) a = La.sub(a, b); c = La.mul(La.inv(a), c); }
        return out(Tools.missing(z, pi, c, m.Sigma, tmiss, mdx));
    }

    // ------------------------------------------------------------------ volatility

    /** ARCH tests of one series with m lags. */
    public static MtsTable archTest(double[] rt, int lag) { return out(Checks.archTest("the series", rt, lag)); }
    /** Four tests for changing variances and covariances. */
    public static MtsTable MarchTest(MtsData z) { return MarchTest(z, 10); }
    public static MtsTable MarchTest(MtsData z, int lag) { return out(Checks.marchTest(z, lag)); }
    /** The same tests for the residuals of a volatility model. */
    public static MtsTable MCHdiag(MtsVol v) { return MCHdiag(v, 10); }
    public static MtsTable MCHdiag(MtsVol v, int m) { return out(v.check(m)); }
    /** at: the series; Sigmav: one row per period with the k x k volatility matrix stacked by columns. */
    public static MtsTable MCHdiag(MtsData at, double[][] Sigmav, int m) { return out(Checks.mchDiag(at.x, Sigmav, m)); }
    /** Exponentially weighted covariances; a lambda of zero or less is estimated. */
    public static MtsVol EWMAvol(MtsData z, double lambda) { return out(Vol.ewma(z, lambda)); }
    /** BEKK(1,1) model of two to four series. */
    public static MtsVol BEKK11(MtsData z) { return BEKK11(z, true); }
    public static MtsVol BEKK11(MtsData z, boolean includeMean) { return out(Vol.bekk(z, includeMean)); }
    /** Volatility by recursive regressions and a GARCH(1,1) for each component. */
    public static MtsVol MCholV(MtsData z) { return MCholV(z, 36, 0.96, 0); }
    public static MtsVol MCholV(MtsData z, int size, double lambda, int p) { return out(Vol.cholesky(z, size, lambda, p)); }
    /** First step for DCC and copula models: a GARCH(1,1) per series; cond "norm" or "std" (Student t). */
    public static MtsVol dccPre(MtsData z) { return dccPre(z, true, 0, "norm"); }
    public static MtsVol dccPre(MtsData z, String cond) { return dccPre(z, true, 0, cond); }
    public static MtsVol dccPre(MtsData z, boolean includeMean, int p, String cond) { return out(Vol.pre(z, includeMean, p, student(cond))); }
    private static boolean student(String c) { return !c.toLowerCase().startsWith("n"); }
    /** Dynamic correlations of the standardised residuals of dccPre, by Tse and Tsui, with t innovations. */
    public static MtsVol dccFit(MtsVol pre) { return dccFit(pre, "TseTsui", "std"); }
    /** type "TseTsui" or "Engle"; cond "std" or "norm". The result holds covariance matrices of the series. */
    public static MtsVol dccFit(MtsVol pre, String type, String cond) { return out(Vol.dcc(Vol.standardised(pre), type, student(cond), 0, pre)); }
    /** The same from standardised residuals; the result holds correlation matrices. */
    public static MtsVol dccFit(MtsData rt, String type, String cond) { return out(Vol.dcc(rt, type, student(cond), 0, null)); }
    /** The standardised residuals of dccPre as a data set. */
    public static MtsData sresi(MtsVol pre) { return Vol.standardised(pre); }
    /** Time-varying t copula of standardised residuals; g1 and g2 are starting values. */
    public static MtsVol mtCopula(MtsData rt, double g1, double g2) { return mtCopula(rt, g1, g2, null, true); }
    /** grp gives the sizes of groups with equal correlations (or null); includeTh0 = false fixes the average angles. */
    public static MtsVol mtCopula(MtsData rt, double g1, double g2, int[] grp, boolean includeTh0) { return out(Vol.copula(rt, g1, g2, grp, 0, includeTh0)); }
    /** GO-GARCH(1,1); how is "ica" (independent components) or "ml" (maximum likelihood). */
    public static MtsVol gogarch(MtsData z) { return gogarch(z, "ica"); }
    public static MtsVol gogarch(MtsData z, String how) { return out(Vol.gogarch(z, how)); }
    /** Principal volatility components from m lags of the squares, after a VAR(p). */
    public static MtsTable comVol(MtsData z) { return comVol(z, 10, 1); }
    public static MtsTable comVol(MtsData z, int m, int p) { return out(Vol.comVol(z, m, p, false)); }

    // ------------------------------------------------------------------ factors and groups

    /** Principal components of the covariance matrix. */
    public static MtsTable princomp(MtsData z) { return out(Factors.pca(z, false)); }
    /** cor = true uses the correlation matrix. */
    public static MtsTable princomp(MtsData z, boolean cor) { return out(Factors.pca(z, cor)); }
    /** Factor model by maximum likelihood; rotation "none" or "varimax". */
    public static MtsTable factanal(MtsData z, int factors, String rotation) { return out(Factors.fa(z, factors, rotation)); }
    /** Factors of a panel with more series than periods. */
    public static MtsTable apca(MtsData z, int m) { return out(Factors.apca(z, m)); }
    /** Constrained factor model: loadings are H times a small matrix. */
    public static MtsTable hfactor(MtsData z, double[][] H, int r) { return out(Factors.constrained(z, H, r)); }
    /** Stock and Watson's diffusion index forecasts of y from m components of x. */
    public static MtsTable SWfore(double[] y, MtsData x, int orig, int m) { return out(Factors.diffusion(y, x, orig, m)); }
    /** Correlations over the last span rows up to row end, averaged within groups of the given sizes. */
    public static double[][] SCCor(MtsData z, int end, int span, int[] grp) {
        Estim.need(span > 1 && end >= span && end <= z.T(), "use a span of at least 2 rows that ends between row " + span + " and " + z.T() + ".");
        return Vol.blocks(La.cor(La.rows(z.x, end - span, end)), grp);
    }
    /** Groups series that share an AR(p) model: K groups, burnin and rep draws of the Gibbs sampler. */
    public static MtsCluster MBcluster(MtsData z, int p, int K, int burnin, int rep) { return MBcluster(z, p, K, burnin, rep, 1); }
    public static MtsCluster MBcluster(MtsData z, int p, int K, int burnin, int rep, long seed) { MtsCluster c = MtsCluster.fit(z, p, K, burnin, rep, seed); if (!quiet) c.summary(); return c; }

    // ------------------------------------------------------------------ matrices

    /** Recursive least squares without constant: {coefficients per row, one-step errors} after the first ist rows. */
    public static double[][][] RLS(double[] y, double[][] x, int ist) { return Vol.rls(y, x, ist); }
    /** Lower half of a symmetric matrix, column by column. */
    public static double[] Vech(double[][] m) { return Tools.vech(m); }
    /** The symmetric matrix with this lower half. */
    public static double[][] VechM(double[] v) { return Tools.unvech(v); }
    /** Symmetric square root and its inverse. */
    public static double[][][] msqrt(double[][] m) { return new double[][][]{La.symPow(m, 0.5), La.symPow(m, -0.5)}; }
    /** Product of two matrix polynomials I - A1 B - A2 B^2 ...: A and B have one block of k columns per lag. */
    public static double[][] Mtxprod(double[][] A, double[][] B) { int k = A.length; return La.join(Tools.product(Tools.mats(A, k, "A"), Tools.mats(B, k, "B"), k)); }

    /** Lists the functions by task. */
    public static void guide() {
        System.out.println(njava.Out.fit(new StringBuilder(njava.Out.title("NJTS: multivariate time series")).append('\n').append("""
            data          MtsData.read, .of, .cols, .log, .diff, .plot, .describe
            look          ccm  mq  MTSplot  MarchTest
            VAR           VARorder  VAR  refVAR  VARchi  GrangerTest  BVAR  VARs
            VMA, VARMA    VMAorder  Eccm  VMA  VMAe  VARMA  refVARMA  sVARMA
            structure     Kronid  Kronfit  SCMid  SCMid2  SCMfit
            cointegration adfTest  urppTest  coTest  ECMvar1  ECMvar  VARecm
            with x        VARXorder  VARX  VARXirf  REGts  Mlm  tfm  tfm1  tfm2
            check         MTSdiag  MCHdiag  backtest  Btfm2
            use           VARpred  VARMApred  VARirf  FEVdec  VARMAcov  Vmiss
            volatility    EWMAvol  BEKK11  dccPre  dccFit  mtCopula  MCholV
                          gogarch  comVol
            factors       princomp  factanal  apca  hfactor  SWfore  MBcluster
            simulate      VARMAsim

            Every model:  m.summary()  m.refine(1.96)  m.exact()  m.diagnose()
                          m.forecast(8)  m.irf(12)  m.fevd(12)  m.psi(5)
            Every table:  t.show()  t.plot()  t.get("name")  t.contents()
            """).append(njava.Out.end())));
    }
}
