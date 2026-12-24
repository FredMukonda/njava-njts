// The sample code of chapter 3 with NJTS: VMA and VARMA models. Data from your folder Documents\NJTS using Njava.

// ===== Step 1: returns of two deciles: a VMA(1) =====================================
MtsData da = MtsData.read("m-dec15678-6111.txt");
MtsData rtn = da.cols("dec5 dec8").logReturns().times(100).named("d5", "d8");
MTSplot(rtn);
ccm(rtn, 6);
VMAorder(rtn, 20);
MtsModel m1 = VMA(rtn, 1);
MTSdiag(m1);
MtsModel m2 = VMAe(rtn, 1);                       // exact likelihood

// ===== Step 2: differencing too often: IBM and Coca-Cola ============================
MtsData lrtn = MtsData.read("m-ibmko-0111.txt").cols(2, 3).logReturns().times(100);
ccm(lrtn);
mq(lrtn, 10);
MtsData yt = diffM(lrtn);
VMA(lrtn, 1, false);
VMA(yt, 1, false);                                // a unit root in the MA part shows the mistake

// ===== Step 3: a VARMA(2,1): theory and simulation ==================================
double[][] phi = {{.816, -.623, -.643, .592}, {-1.116, 1.074, .615, -.133}};
double[][] theta = {{0, -1.248}, {-.801, 0}};
double[][] sig = {{4, 2}, {2, 5}};
VARMAcov(phi, theta, sig, 2);
Eccm(VARMAsim(400, phi, theta, sig), 5, 6);
Eccm(MtsData.read("ushog.txt"), 5, 6);            // US hog data

// ===== Step 4: consumption and income ===============================================
MtsData pce = MtsData.read("m-pce.txt").cols("pce"), dspi = MtsData.read("m-dspi.txt").cols("dspi");
MtsData zt = diffM(pce.with(dspi).log()).times(100).named("pceg", "dspig");
VARorder(zt);
refVAR(VAR(zt, 3), 1);
Eccm(zt, 6, 6);
MtsModel v = VARMA(zt, 3, 1);
MtsModel va = refVARMA(v, 0.8);
MtsModel vb = refVARMA(va, 1);
MTSdiag(vb);
VARMAirf(vb, 12, false);

// ===== Step 5: housing starts and mortgage rates ====================================
MtsData h = MtsData.read("m-hsmort7112.txt");
MtsData dzt = diffM(h.cols("hs").times(0.001).with(h.cols("mort")));
VARorder(dzt);
refVAR(VAR(dzt, 4), 1);
Eccm(dzt, 6, 6);
MtsModel a = refVARMA(VARMA(dzt, 2, 1), 0.8);
MtsModel b = refVARMA(refVARMA(a, 1), 1);
MTSdiag(b);
MtsModel c = refVARMA(VARMA(dzt, 1, 2), 0.6);
VARMApred(b, 6).plot();
