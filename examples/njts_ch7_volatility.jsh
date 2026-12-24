// The sample code of chapter 7 with NJTS: multivariate volatility. Data from your folder Documents\NJTS using Njava.

// ===== Step 1: do variances change over time? =======================================
MtsData rtn = MtsData.read("m-dec125910-6111.txt").cols(2, 4).logReturns();
MtsModel m1 = VAR(rtn, 1);
MarchTest(m1.residualData());

// ===== Step 2: exponentially weighted moving average ================================
MtsVol e = EWMAvol(m1.residualData(), -1);        // -1: lambda is estimated
MCHdiag(e);
e.plot();

// ===== Step 3: BEKK for IBM and the S&P 500 =========================================
MtsVol b = BEKK11(MtsData.read("m-ibmsp-6111.txt").cols(2, 3).logReturns());
MCHdiag(b);

// ===== Step 4: Cholesky approach: IBM, S&P 500, Coca-Cola ===========================
MtsData rt = MtsData.read("m-ibmspko-6111.txt").cols(2, 4).logReturns();
MtsVol c = MCholV(rt);
MCHdiag(c);

// ===== Step 5: dynamic conditional correlations =====================================
MtsVol p = dccPre(rt, true, 0, "norm");
MtsVol d1 = dccFit(p);                            // Tse and Tsui
MtsVol d2 = dccFit(p, "Engle", "std");
MCHdiag(d1);
MCHdiag(d2);
d1.plot();

// ===== Step 6: GO-GARCH and t copula ================================================
MtsVol g = gogarch(rt);
MCHdiag(g);
MtsVol ps = dccPre(rt, true, 0, "std");
MtsVol t1 = mtCopula(sresi(ps), 0.8, 0.04);
MCHdiag(t1);
MtsVol t2 = mtCopula(sresi(ps), 0.8, 0.04, null, false);

// ===== Step 7: common volatility of seven exchange rates ============================
MtsData fx = MtsData.read("w-fx7.txt").cols(4, 10).log().diff();
comVol(fx).plot();
