// The sample code of chapter 2 with NJTS: VAR models. Data from your folder Documents\NJTS using Njava.

// ===== Step 1: theory of a VAR(1) ===================================================
double[][] phi1 = {{.2, .3}, {-.6, 1.1}};         // typed by rows
double[][] sig = {{1, .8}, {.8, 2}};
VARMAcov(phi1, null, sig, 2);                     // autocovariances and cross-correlations

// ===== Step 2: growth of GDP: UK, Canada, USA =======================================
MtsData gdp = MtsData.read("q-gdp-ukcaus.txt").cols(3, 5).log();
MtsData z = diffM(gdp).times(100);
MtsModel m1 = VAR(z, 2);

// ===== Step 3: Bayesian estimation ==================================================
double[][] C = new double[7][7], V0 = new double[3][3];
for (int i = 0; i < 7; i++) C[i][i] = 0.1;
for (int i = 0; i < 3; i++) V0[i][i] = 1;
BVAR(z, 2, C, V0);

// ===== Step 4: order, joint test, smaller model =====================================
VARorder(z);
mq(m1.residualData(), 24, 18);
VARchi(z, 2, 1.645);
VARchi(z, 2, 1.96);
MtsModel m2 = refVAR(m1, 1.96);
MTSdiag(m2, 24, 12);

// ===== Step 5: forecasts, impulse responses, variance decomposition =================
VARpred(m1, 8).plot();
VARirf(m2, 12);
VARirf(m2, 12, false);
FEVdec(m2, 6);
