// Zambia 1966 to 2024: growth, inflation and the kwacha. World Bank data that come with the package.

// ===== Step 1: the data =============================================================
MtsData raw = MtsData.read("zambia_1966_2024.csv");
MtsData kwacha = raw.cols("kwacha").log().diff().times(100);               // depreciation in percent
MtsData prices = raw.cols("inflation").times(0.01).logReturns().times(100); // log changes, as for the kwacha
MtsData now = prices.with(raw.cols("growth")).rows(2, raw.T());            // the kwacha has lost its first year
MtsData z = kwacha.with(now).named("depreciation", "inflation", "growth");
z.describe().show();
MTSplot(z);

// ===== Step 2: unit roots ===========================================================
adfTest(z, 1, "c");
urppTest(z);

// ===== Step 3: a VAR ================================================================
VARorder(z, 4);
MtsModel v = VAR(z, 1);
MtsModel m = refVAR(v, 1.5);
MTSdiag(m, 10, 0);
VARirf(m, 8);                                     // order of the shocks: kwacha, inflation, growth
FEVdec(m, 8);
VARpred(m, 4).plot();

// ===== Step 4: what would the model say about inflation in 1993? ====================
Vpmiss(z, v, 27, new int[]{1, 0, 1});             // row 27 is 1993; 0 marks the series treated as unknown

// ===== Step 5: has the uncertainty changed over time? ===============================
MarchTest(v.residualData(), 5);
EWMAvol(v.residualData(), 0.9).plot();

// ===== Step 6: do incomes in the region move together in the long run? ==============
MtsData y = MtsData.read("gdp_per_person_africa.csv").cols("zambia southafrica").log();
coTest(y, 2, "const");                            // no cointegration at 5%, so growth rates are the right data:
MtsModel g = VAR(y.diff().times(100), 1);
VARirf(g, 6);
