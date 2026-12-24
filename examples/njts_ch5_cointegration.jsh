// The sample code of chapter 5 with NJTS: unit roots and cointegration. Data from your folder Documents\NJTS using Njava.

// ===== Step 1: does US GDP have a unit root? ========================================
MtsData gdp = MtsData.read("q-ungdp-4812.txt").cols("gdp");
VARorder(diffM(gdp));
adfTest(gdp, 3, "n");
adfTest(gdp, 3, "c");
adfTest(gdp, 3, "ct");
urppTest(gdp);

// ===== Step 2: exponential smoothing: S&P 500 and VIX ===============================
MtsData sp = MtsData.read("d-sp500-0412.txt").cols("Adjclose");
MtsData zt = sp.with(MtsData.read("d-vix-0412.txt").cols("VIXClose")).named("SP500", "VIX");
MTSplot(zt);
MtsModel e = refVMA(VMA(diffM(zt), 1, false), 1);

// ===== Step 3: corporate bond yields ================================================
MtsData bnd = MtsData.read("m-bnd.txt").cols(4, 5).named("Aaa", "Baa");
MTSplot(bnd);
VARorder(bnd);
adfTest(bnd, 3, "c");
MtsTable j = coTest(bnd, 2, "none");
double[][] beta = {{1}, {-0.886}};                // the relation Aaa - 0.886 Baa
MtsModel m1 = ECMvar1(bnd, 3, beta, false);        // false: no constant
MtsModel m2 = refECMvar1(m1, 1);
MtsModel m3 = ECMvar(bnd, 3, beta, false);         // the relation is estimated too
MTSdiag(m3);

// ===== Step 4: GNP, money and interest rates ========================================
MtsData q = MtsData.read("q-4macro.txt");
MtsData y = q.cols("rgnp").log().with(q.cols("tb3m")).with(q.cols("m1sk").log()).with(q.cols("gs10")).named("rgnp", "tb3m", "lnm1", "gs10");
MTSplot(y);
VARorderI(y);
coTest(y, 5, "none");
MtsTable jc = coTest(y, 5, "const");
MtsModel n1 = ECMvar1(y, 6, relations(jc, 2));
MtsModel n2 = refECMvar1(n1, 0.8);
MTSdiag(n2);
VARpred(n2, 8).plot();
