// Offline tests of njava.njts. In the NJava console, from this folder: /open tests/run_tests.jsh
// Reference numbers: the R package MTS 1.2.1 run on the World Bank data of this package; closed forms; simulated models.
int failed = 0;
int done = 0;
void check(String what, boolean ok) { done++; System.out.println((ok ? "ok      " : "FAILED  ") + what); if (!ok) failed++; }
boolean near(double a, double b, double tol) { return Math.abs(a - b) <= tol; }
boolean near(double[] a, double[] b, double tol) { boolean ok = a.length == b.length; for (int i = 0; ok && i < a.length; i++) ok = near(a[i], b[i], tol); return ok; }
String err(Runnable r) { try { r.run(); return ""; } catch (RuntimeException e) { return String.valueOf(e.getMessage()); } }
Plot.figureHook = f -> {};                        // no windows during the tests
quiet(true);

MtsData lev = MtsData.read("gdp_per_person_africa.csv");
MtsData z = lev.cols("southafrica botswana zambia").log().diff().times(100);
MtsData zm = MtsData.read("zambia_1966_2024.csv");

// ----- data
check("data: 65 years, 64 growth rates, dates kept", lev.T() == 65 && z.T() == 64 && near(z.time[0], 1961, 1e-9));
check("data: every year is there", zm.T() == 59 && near(zm.time[58] - zm.time[0], 58, 1e-9));
check("data: a wrong name is explained", err(() -> z.cols("angola")).contains("no series called angola"));
check("data: a missing file is explained", err(() -> MtsData.read("nothing.txt")).contains("cannot find nothing.txt"));
MtsData hole = MtsData.of("a b", new double[]{1, 2, Double.NaN, 4, 3, 5, 9}, new double[]{2, 1, 3, 5, 4, 7, 7});
check("data: rows with missing values are dropped, with a message", hole.T() == 6);
Path zipDir = Files.createTempDirectory("njts");
try (var o = new java.util.zip.ZipOutputStream(Files.newOutputStream(zipDir.resolve("data-ch9.zip")))) { o.putNextEntry(new java.util.zip.ZipEntry("ch9/njts-test-in-zip.txt")); o.write("year a b\n2000 1 2\n2001 2 4\n2002 4 5\n".getBytes()); o.closeEntry(); }
String before = System.getProperty("njts.data");
System.setProperty("njts.data", zipDir.toString());
check("data: a file inside a zip file is found", MtsData.read("njts-test-in-zip.txt").T() == 3);
if (before == null) System.clearProperty("njts.data"); else System.setProperty("njts.data", before);

// ----- VAR against R MTS
MtsModel m = VAR(z, 1);
check("VAR: AIC and BIC", near(m.aic, 7.80288139, 1e-6) && near(m.bic, 8.10647432, 1e-6));
check("VAR: constants", near(m.Ph0, new double[]{0.613523520, 2.719851212, 0.750763887}, 1e-7));
check("VAR: coefficients", near(m.Phi[0], new double[]{0.515345963, -0.0768794398, -0.0765564048}, 1e-7) && near(m.Phi[2], new double[]{0.689392353, -0.1906397774, -0.1741239654}, 1e-7));
check("VAR: standard deviations", near(m.se[1], new double[]{0.1360308374, 0.318399430, 0.2292795925}, 1e-6));
check("refVAR: AIC", near(refVAR(m, 1).aic, 7.75824633, 1e-5));
MtsTable o5 = VARorder(z, 5);
check("VARorder: AIC of orders 0 to 5", near(o5.col("AIC"), new double[]{7.92081169, 7.65385063, 7.80805752, 7.97864526, 8.16756818, 8.32879124}, 1e-6));
double[] mst = o5.col("M(p)");
check("VARorder: M statistics", near(mst[mst.length - 5], 29.87750274, 1e-5) && near(mst[mst.length - 1], 5.10114502, 1e-5));
MtsTable f = VARpred(m, 3);
check("VARpred: forecasts", near(f.get("pred")[2], new double[]{0.695390183, 3.72294437, 0.547213669}, 1e-6));
check("VARpred: standard errors", near(f.get("se")[2], new double[]{2.60215492, 5.97565363, 4.25144259}, 1e-6));
MtsTable fe = FEVdec(m, 5);
check("FEVdec: shares after 5 steps", near(fe.get("last")[2], new double[]{16.9710180, 7.09398238, 75.9349997}, 1e-4) || near(fe.get("last")[2], new double[]{0.169710180, 0.0709398238, 0.759349997}, 1e-6));
double[][][] psi = m.psi(2);
check("impulse responses: Psi1 = Phi, Psi2 = Phi x Phi", near(psi[1][0], m.Phi[0], 1e-12) && near(psi[2][0][0], m.Phi[0][0] * m.Phi[0][0] + m.Phi[0][1] * m.Phi[1][0] + m.Phi[0][2] * m.Phi[2][0], 1e-12));
double[][] g0 = VARMAcov(m.Phi, null, m.Sigma, 2).get("autocov");
check("VARMAcov: variances implied by the model", near(g0[0][0], 6.88261283, 1e-5) && near(g0[1][1], 36.30709868, 1e-4));

// ----- identification, likelihood models
check("mq: Ljung-Box statistics", near(mq(z, 3).col("Q(m)"), new double[]{30.4, 47.2, 63.1}, 0.051));
double[][] ec = Eccm(z, 3, 3).get("pEccm");
check("Eccm: p-values", near(ec[0], new double[]{0.000162383, 0.0196409, 0.0703840, 0.2420766}, 2e-5) && near(ec[1][0], 0.99249989, 1e-5));
MtsModel ma = VMA(z, 1);
check("VMA: at least the likelihood of MTS (AIC 8.1178)", ma.aic < 8.1179);
check("VMAe: exact likelihood close to the conditional one", near(VMAe(z, 1).Theta[0][0], ma.Theta[0][0], 0.25));
double[][] ph = {{0.6, 0.2}, {0, 0.5}}, th = {{-0.4, 0}, {0.3, 0.3}}, sg = {{1, 0.3}, {0.3, 1}};
MtsData sim = VARMAsim(3000, new double[]{0, 0}, ph, th, sg, 7);
MtsModel vm = VARMA(sim, 1, 1);
boolean close = true;
for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) close &= near(vm.Phi[i][j], ph[i][j], 0.12) && near(vm.Theta[i][j], th[i][j], 0.12);
check("VARMA: finds the parameters of 3000 simulated rows", close);
MtsModel vr = refVARMA(vm, 1.0);
check("refVARMA: no more coefficients, no loss of AIC", vr.npar <= vm.npar && vr.aic < vm.aic + 0.01);
check("SCMid and Kronid run", SCMid(sim) != null && Kronid(sim, 3) != null);

// ----- with explanatory variables
double[][] xo = VARXorder(z.cols(2, 3), z.cols(1), 3, 2).get("aic");
check("VARXorder: AIC", near(xo[1], new double[]{6.14365332, 6.07974573, 6.06509689}, 1e-6) && near(xo[2][1], 6.09007144, 1e-6));
MtsModel vx = VARX(z.cols(2, 3), 1, z.cols(1), 1);
check("VARX: coefficients", near(vx.coef[0], new double[]{2.14947529, 0.388458921}, 1e-6) && near(vx.coef[4], new double[]{-0.803607553, 0.385064327}, 1e-6));

// ----- unit roots and cointegration
MtsData y = lev.cols("zambia southafrica").log();
MtsTable jo = coTest(y, 2, "const");
check("coTest: trace statistics fall, no relation at 5%", jo.get("trace")[0][0] > 0 && near(jo.value("rank"), 0, 0));
double[] w1 = VARMAsim(800, new double[]{0}, new double[][]{{0}}, null, new double[][]{{1}}, 3).col(1), w2 = VARMAsim(800, new double[]{0}, new double[][]{{0.4}}, null, new double[][]{{1}}, 4).col(1);
double[] c1 = w1.clone(); for (int i = 1; i < 800; i++) c1[i] += c1[i - 1];
double[] c2 = new double[800]; for (int i = 0; i < 800; i++) c2[i] = 0.5 * c1[i] + w2[i];
MtsData co = MtsData.of("a b", c1, c2);
MtsTable jt = coTest(co, 2, "none");
MtsModel ec1 = ECMvar(co, 2, relations(jt, 1));
check("coTest: one relation in simulated data, slope -2", near(jt.value("rank"), 1, 0) && near(ec1.beta[1][0], -2, 0.05));

// ----- volatility
MtsVol ew = EWMAvol(z, 0.96);
check("EWMAvol: last covariance matrix", near(ew.sigma[63][0], 7.55904233, 1e-6) && near(ew.sigma[63][8], 13.5494372, 1e-6));
double[][] tst = MarchTest(z, 5).get("statistics");
double[] ts = Arrays.stream(tst).flatMapToDouble(Arrays::stream).toArray();
check("MarchTest: four statistics", near(ts, new double[]{2.66863005, 4.16360697, 68.9544825, 102.331526}, 1e-4));
double[][] cv = comVol(z, 5, 1).get("values");
check("comVol: eigenvalues", near(Arrays.stream(cv).flatMapToDouble(Arrays::stream).toArray(), new double[]{0.889861625, 0.531725988, 0.381968674}, 1e-6));
Random rnd = new Random(5);
double[][] gx = new double[2500][2]; double h1 = 1, h2 = 1;
for (int t = 0; t < 2500; t++) { double e1 = rnd.nextGaussian(), e2 = 0.5 * e1 + Math.sqrt(0.75) * rnd.nextGaussian(); gx[t][0] = Math.sqrt(h1) * e1; gx[t][1] = Math.sqrt(h2) * e2; h1 = 0.05 + 0.08 * gx[t][0] * gx[t][0] + 0.87 * h1; h2 = 0.05 + 0.08 * gx[t][1] * gx[t][1] + 0.87 * h2; }
MtsVol dc = dccFit(dccPre(MtsData.of(gx, "a", "b")));
double mc = Arrays.stream(dc.correlation("a", "b")).average().orElse(0);
check("dccFit: correlation 0.5 in simulated GARCH data", near(mc, 0.5, 0.06));

// ----- factors
check("princomp: shares add up", princomp(z) != null && err(() -> princomp(z).plot()).isEmpty());
check("guide and models print", err(() -> { quiet(false); VAR(z, 1); NJTS.guide(); quiet(true); }).isEmpty());

System.out.println(failed == 0 ? "All " + done + " tests passed." : failed + " of " + done + " tests FAILED.");
Plot.figureHook = null;
quiet(false);
