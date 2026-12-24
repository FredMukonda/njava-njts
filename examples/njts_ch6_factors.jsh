// The sample code of chapter 6 with NJTS: seasonal models, explanatory variables, missing values, factors, clusters.
// Data from your folder Documents\NJTS using Njava.

// ===== Step 1: seasonal model: houses sold and started ==============================
MtsData zt = MtsData.read("m-hsoldhst6312.txt").cols(3, 4).log();
MTSplot(zt);
MtsModel s1 = sVARMA(zt, new int[]{0, 1, 3}, new int[]{0, 1, 1}, 12);
MtsModel s2 = refsVARMA(s1, 1.2);
MTSdiag(s2);
sVARMApred(s2, 12).plot();

// ===== Step 2: principal components =================================================
MtsData dur = MtsData.read("m-amdur.txt").cols(3, 6).times(0.001);
princomp(dur).plot();
princomp(VAR(dur, 1).residualData());

// ===== Step 3: petrol and heating oil, explained by oil and gas =====================
MtsData da = MtsData.read("m-gasoil.txt");
MtsData y = da.cols(3, 4), x = da.cols(5, 6);
VARXorder(y, x, 11, 2);
MtsModel v = refVARX(VARX(y, 2, x, 1), 1);
MTSdiag(v);
VARXirf(v, 12);
Mlm(y, x);
MtsModel r = refREGts(REGts(y, 2, x), 1.2);
MTSdiag(r);

// ===== Step 4: missing values =======================================================
MtsData gdp = MtsData.read("q-gdp-ukcaus.txt").cols(3, 5).log();
MtsModel g = VAR(gdp, 3);
Vmiss(gdp, g, 50);
Vpmiss(gdp, g, 50, new int[]{1, 0, 0});           // 0: missing, 1: observed

// ===== Step 5: factors of ten stock returns =========================================
MtsData rtn = MtsData.read("m-tenstocks.txt").cols(2, 11).logReturns();
princomp(rtn, true);
factanal(rtn, 3, "none");
factanal(rtn, 3, "varimax");
double[][] H = new double[10][3];                 // three industries
for (int i = 0; i < 10; i++) H[i][i < 4 ? 0 : i < 7 ? 1 : 2] = 1;
hfactor(rtn, H, 3);
apca(MtsData.read("m-sp100y2011.txt"), 3).plot(); // 100 stocks, 12 months

// ===== Step 6: forecasts with a diffusion index =====================================
MtsData drate = diffM(MtsData.read("m-unempstatesAdj.txt"));
double[] y1 = drate.rows(5, 415).col(1);
MtsData x1 = drate.rows(4, 414).with(drate.rows(3, 413)).with(drate.rows(2, 412)).with(drate.rows(1, 411));
for (int n : new int[]{10, 20, 30, 50, 200}) SWfore(y1, x1, 350, n);

// ===== Step 7: groups of states =====================================================
MtsCluster k3 = MBcluster(drate, 4, 3, 1000, 1000);
MtsCluster k4 = MBcluster(drate, 4, 4, 1000, 1000);
