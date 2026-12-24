// The sample code of chapter 4 with NJTS: Kronecker indices and scalar components. Data from your folder Documents\NJTS using Njava.

// ===== Step 1: which coefficients do the indices leave free? ========================
Kronspec(2, 1, 1);

// ===== Step 2: flour prices, Kronecker approach =====================================
MtsData da = MtsData.read("flourc.txt");
Kronid(da, 3);
MtsModel k = Kronfit(da, 1, 1, 1);
MtsModel k2 = refKronfit(k, 1);
MTSdiag(k2);

// ===== Step 3: flour prices, scalar components ======================================
SCMid(da);
SCMid2(da, 1, 1, 0.01);
SCMid2(da, 2, 0, 0.01);
int[][] scms = {{1, 0}, {1, 0}, {1, 1}};          // one pair (p, q) per component
int[] Tdx = {2, 3, 1};                            // the series whose coefficient is set to 1
MtsModel s = SCMfit(da.times(100), scms, Tdx);
MtsModel s2 = refSCMfit(s, 1.0);
MTSdiag(s2);

// ===== Step 4: GDP of UK, Canada and USA ============================================
MtsData zt = diffM(MtsData.read("q-gdp-ukcaus.txt").cols(3, 5).log());
SCMid(zt);
SCMid2(zt, 2, 1);
MtsModel g = SCMfit(zt, new int[][]{{0, 0}, {1, 0}, {0, 1}}, new int[]{3, 1, 2});
MtsModel g2 = refSCMfit(refSCMfit(g, 0.8), 1.5);
MTSdiag(g2);
Kronid(zt, 4);
MtsModel gk = refKronfit(Kronfit(zt, 1, 1, 0), 0.8);
MTSdiag(gk);
Kronpred(gk, 4).plot();
