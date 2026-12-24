// First steps with NJTS: growth of three neighbours. No internet needed. Paste it into the Workbench console.

// ===== Step 1: what there is ========================================================
NJTS.guide();

// ===== Step 2: the data =============================================================
// GDP per person of six African countries, World Bank, comes with the package
MtsData level = MtsData.read("gdp_per_person_africa.csv").cols("southafrica botswana zambia");
MtsData z = level.log().diff().times(100);        // growth in percent
z.describe().show();
MTSplot(z);

// ===== Step 3: do the countries depend on each other? ===============================
ccm(z, 6);                                        // correlations between one country and the past of another
mq(z, 6);
VARorder(z, 5);                                   // how many lags?

// ===== Step 4: a VAR model ==========================================================
MtsModel m = VAR(z, 1);
MtsModel small = refVAR(m, 1.0);                  // drop coefficients with |t| below 1
MTSdiag(small);                                   // is anything left in the residuals?

// ===== Step 5: use it ===============================================================
MtsTable f = VARpred(small, 5);
f.plot();
VARirf(small, 8);                                 // effect of a shock in one country on the others
FEVdec(small, 8);
GrangerTest(z, 1, "southafrica");                 // does South Africa help to forecast the others?

// ===== Step 6: numbers for your own calculations ====================================
double[][] A = small.Phi;                         // the coefficient matrices, one row per equation
System.out.println(String.format("effect of last year's growth in South Africa on Zambia: %.3f", A[2][0]));
System.out.println(small.table());                 // all coefficients as a table
