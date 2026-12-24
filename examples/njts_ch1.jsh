// The sample code of chapter 1 with NJTS. It reads the data from the zip files in your folder Documents\NJTS using Njava.

// ===== Step 1: US GDP and unemployment (figures 1.1 to 1.3) =========================
MtsData da = MtsData.read("q-gdpunemp.txt");
da.head();
MtsData zt = da.cols("gdp").log().with(da.cols("rate")).named("ln(GDP)", "Unrate");
MTSplot(zt);
MtsData dzt = diffM(zt).named("GDP growth", "Change rate");
MTSplot(dzt);
Plot.show(Plot.scatter("Growth and the change in unemployment", "GDP growth", "Change rate", dzt.col(1), dzt.col(2), true));

// ===== Step 2: housing starts of three regions (figure 1.4) =========================
MtsData hstarts = MtsData.read("m-hstarts-3divisions.txt");
hstarts.head();
MTSplot(hstarts.cols(3, 5));

// ===== Step 3: unemployment of the 50 states (figure 1.5) ===========================
MtsData rate = MtsData.read("m-unemp-states.txt");
rate.head(3);
rate.together("Unemployment of the 50 states");
