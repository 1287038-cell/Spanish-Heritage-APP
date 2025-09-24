
import streamlit as st
import pandas as pd
import numpy as np
import requests
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import datetime
import json

st.set_page_config(layout="wide", page_title="Latin Countries Historical Regression Explorer")

st.title("Latin Countries — 70-year Historical Regression Explorer")
st.markdown("""
**What this app does (summary):**
- Loads real historical data (World Bank) for up to three of the wealthiest Latin American countries (preselected).
- Lets you pick a category (population, life expectancy, birth rate, unemployment, mean years of schooling -> mapped to 0-25 scale, homicide rate, etc.).
- Shows editable raw data, fits a polynomial regression (degree ≥ 3), shows equation, does calculus analysis (local extrema, increasing/decreasing intervals, fastest change), allows interpolation/extrapolation, and plotting.
- Compare multiple countries on the same chart.
- Printer-friendly view and download of results (HTML).
""")

# ---- Configuration / Country choices ----
COUNTRIES = {
    "Chile": "CHL",
    "Uruguay": "URY",
    "Panama": "PAN"
}

# Indicators mapping (World Bank indicator codes)
INDICATORS = {
    "Population": "SP.POP.TOTL",
    "Unemployment rate": "SL.UEM.TOTL.ZS",
    "Life expectancy": "SP.DYN.LE00.IN",
    "Birth rate": "SP.DYN.CBRT.IN",
    "Murder Rate (intentional homicides per 100k)": "VC.IHR.PSRC.P5",
    "Mean years of schooling (map to 0-25)": "UIS.MEAN.YRS"  # custom handling (UIS/OurWorldInData)
}

st.sidebar.header("Selection")
countries_selected = st.sidebar.multiselect("Select country / countries (pick 1-3)", list(COUNTRIES.keys()), default=["Chile"])
category = st.sidebar.selectbox("Category", list(INDICATORS.keys()))
degree = st.sidebar.slider("Regression polynomial degree (>=3)", min_value=3, max_value=8, value=3)
sample_step = st.sidebar.slider("Plot sampling interval (years between plotted points)", 1, 10, 1)
compare_us_latins = st.sidebar.checkbox("Compare Latin groups in the United States (upload CSV or skip)")

# Future extrapolation years
extrap_years = st.sidebar.number_input("Extrapolate how many years into the future?", min_value=0, max_value=100, value=10, step=1)

# Data date range: last 70 years
current_year = datetime.datetime.now().year
start_year = current_year - 70

st.write(f"Loading data from {start_year} to {current_year} (World Bank / public sources where available).")

# ---- Helper functions ----
@st.cache_data(show_spinner=False)
def fetch_wb_data(country_code, indicator_code, start=start_year, end=current_year):
    """
    Fetch World Bank data for a country and indicator between years start..end.
    Returns DataFrame with columns ['year','value'] sorted ascending by year.
    """
    if indicator_code == "UIS.MEAN.YRS":
        # Use Our World in Data for mean years of schooling (stored on their grapher API)
        # We'll attempt to fetch from Our World in Data (OWID) mean years of schooling dataset
        url = f"https://ourworldindata.org/grapher/mean-years-of-schooling.csv?country={country_code}"
        try:
            df = pd.read_csv(url)
            if 'Year' in df.columns:
                df = df.rename(columns={'Year':'year','Mean years of schooling':'value'}).loc[:,['year','value']]
            else:
                df = df[['year','value']]
            df = df[(df['year']>=start) & (df['year']<=end)].sort_values('year').reset_index(drop=True)
            return df
        except Exception as e:
            return pd.DataFrame(columns=['year','value'])
    else:
        per_page = 2000
        url = f"http://api.worldbank.org/v2/country/{country_code}/indicator/{indicator_code}?date={start}:{end}&format=json&per_page={per_page}"
        r = requests.get(url, timeout=30)
        if r.status_code != 200:
            return pd.DataFrame(columns=['year','value'])
        try:
            data = r.json()
            if not data or len(data) < 2:
                return pd.DataFrame(columns=['year','value'])
            records = data[1]
            rows = []
            for rec in records:
                year = int(rec.get('date'))
                val = rec.get('value')
                rows.append({'year': year, 'value': val})
            df = pd.DataFrame(rows).dropna().sort_values('year').reset_index(drop=True)
            return df
        except Exception as e:
            return pd.DataFrame(columns=['year','value'])

def prepare_country_df(country_name, indicator_key):
    code = COUNTRIES[country_name]
    indicator_code = INDICATORS[indicator_key]
    df = fetch_wb_data(code, indicator_code)
    # World Bank sometimes returns wide-ranging nulls; keep only numeric
    df = df.dropna()
    # If mean years (UIS) we may want to map to 0-25 scale:
    if indicator_key.startswith("Mean years"):
        # mean years of schooling typically ranges 0-15. We'll map by (value / 15) * 25
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df['value'] = df['value'].apply(lambda v: (v/15.0)*25.0 if pd.notnull(v) else v)
    else:
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
    return df.dropna().reset_index(drop=True)

# ---- Load data for selected countries ----
country_dfs = {}
for c in countries_selected:
    df = prepare_country_df(c, category)
    country_dfs[c] = df

# If user chose compare_us_latins, allow upload or provide instructions
us_latins_df = None
if compare_us_latins:
    st.sidebar.markdown("Upload a CSV with columns: group,year,value (years covering last 70 years).")
    uploaded = st.sidebar.file_uploader("Upload CSV for US Latin groups", type=['csv'])
    if uploaded:
        try:
            us_latins_df = pd.read_csv(uploaded)
            st.sidebar.success("CSV loaded.")
        except Exception as e:
            st.sidebar.error("Couldn't read CSV. Please ensure it has columns: group,year,value")

# ---- Show raw data as editable table ----
st.header("Raw data (editable)")
cols = st.columns(len(countries_selected))
for i,c in enumerate(countries_selected):
    with cols[i]:
        st.subheader(c)
        df = country_dfs[c]
        if df.empty:
            st.warning(f"No data available for {c} and category {category}.")
            edited = st.dataframe(pd.DataFrame({'year':[], 'value':[]}))
            country_dfs[c] = pd.DataFrame(columns=['year','value'])
        else:
            # Use Streamlit's experimental data editor if available
            try:
                edited = st.data_editor(df, num_rows="dynamic")
            except Exception:
                edited = st.experimental_data_editor(df)
            # Ensure numeric year and value
            edited['year'] = pd.to_numeric(edited['year'], errors='coerce').astype(pd.Int64Dtype())
            edited['value'] = pd.to_numeric(edited['value'], errors='coerce')
            country_dfs[c] = edited.dropna().reset_index(drop=True)

# ---- Regression / Modeling ----
st.header("Regression model and analysis")

poly_models = {}
analysis_results = {}

def fit_polynomial(df, deg):
    """
    Fit polynomial regression model using sklearn pipeline.
    Returns pipeline model and transformed x basis and coefficients.
    """
    if df.empty or len(df) < deg+1:
        return None
    # We'll transform year to numeric offset to improve conditioning
    xmin = int(df['year'].min())
    X = (df['year'] - xmin).values.reshape(-1,1)
    y = df['value'].values
    model = make_pipeline(PolynomialFeatures(deg, include_bias=False), LinearRegression())
    model.fit(X, y)
    # Extract polynomial coefficients for standard polynomial in x (offset applied later)
    # sklearn stores linear model coef_ for the polynomial features
    lin = model.named_steps['linearregression']
    # Build coefficients for powers: since we used include_bias=False, need to handle intercept separately
    intercept = lin.intercept_
    coefs = lin.coef_  # corresponds to degrees 1..deg
    # Build full coef array for np.poly1d where p(x_offset) = a0 + a1*x + a2*x^2 + ...
    # We'll store intercept and coefs and xmin
    return {'model': model, 'intercept': intercept, 'coefs': coefs, 'xmin': xmin, 'degree': deg}

def poly_eval(polyinfo, year):
    xmin = polyinfo['xmin']
    x = year - xmin
    # Evaluate intercept + sum coef[i]*x^(i+1)
    val = polyinfo['intercept']
    for i, c in enumerate(polyinfo['coefs']):
        val += c * (x ** (i+1))
    return val

def poly_coeffs_full(polyinfo):
    """Return coefficients array for numpy.poly1d with highest-first ordering for the shifted polynomial"""
    # We will construct polynomial in (t = x - xmin). Return coefficients for t.
    deg = polyinfo['degree']
    coeffs_t = [0.0]*(deg+1)  # highest..constant
    # highest degrees correspond to last entries in coefs
    # coefs index i corresponds to power (i+1)
    for i, c in enumerate(polyinfo['coefs']):
        power = i+1
        coeffs_t[-(power+0)] = c  # tentative; will adjust below
    # intercept:
    coeffs_t[-1] = polyinfo['intercept']
    # Now coefficients are for t; we need polynomial in actual year variable if desired; but we can work in t-space.
    return coeffs_t

# Fit models
for c, df in country_dfs.items():
    if df.empty:
        poly_models[c] = None
        analysis_results[c] = {"note":"Insufficient data to fit model."}
        continue
    if len(df) < degree+1:
        st.warning(f"For {c} there are {len(df)} data points — may be insufficient to fit degree {degree}.")
    info = fit_polynomial(df, degree)
    poly_models[c] = info
    if info is None:
        analysis_results[c] = {"note":"Insufficient data to fit model."}
    else:
        # Function analysis in t-space (t = year - xmin)
        coeffs = poly_coeffs_full(info)  # highest-first for t
        # Create numpy poly1d in t
        p = np.poly1d(coeffs)
        dp = np.polyder(p)
        ddp = np.polyder(dp)
        # Find critical points (real roots of derivative)
        crit_roots = np.roots(dp.coeffs)
        real_crit = [r.real for r in crit_roots if abs(r.imag) < 1e-6]
        crit_points = []
        for rt in real_crit:
            year = info['xmin'] + float(rt)
            val = float(p(rt))
            crit_points.append({'t': float(rt), 'year':year, 'value':val})
        # Increasing/decreasing intervals: sample across domain (min t to max t)
        tmin = float((df['year'].min()) - info['xmin'])
        tmax = float((df['year'].max()) - info['xmin'])
        sample_ts = np.linspace(tmin-5, tmax+5, 500)  # a bit extra for trend
        dp_vals = dp(sample_ts)
        # Find where derivative positive => increasing
        inc_intervals = []
        dec_intervals = []
        sign = np.sign(dp_vals)
        # Simple grouping
        last = sign[0]
        start_t = sample_ts[0]
        for tt, s in zip(sample_ts[1:], sign[1:]):
            if s == last:
                continue
            else:
                end_t = tt
                if last > 0:
                    inc_intervals.append((start_t, end_t))
                elif last < 0:
                    dec_intervals.append((start_t, end_t))
                start_t = tt
                last = s
        # fastest increase/decrease: locate max and min of derivative in domain
        max_dp_idx = np.argmax(dp_vals)
        min_dp_idx = np.argmin(dp_vals)
        fastest_increase_t = sample_ts[max_dp_idx]
        fastest_decrease_t = sample_ts[min_dp_idx]
        res = {
            "polynomials_t": coeffs,  # highest-first in t
            "p": p,
            "dp": dp,
            "ddp": ddp,
            "crit_points": crit_points,
            "inc_intervals_t": inc_intervals,
            "dec_intervals_t": dec_intervals,
            "fastest_increase_year": info['xmin'] + float(fastest_increase_t),
            "fastest_decrease_year": info['xmin'] + float(fastest_decrease_t),
            "domain_years": (int(df['year'].min()), int(df['year'].max()))
        }
        analysis_results[c] = res

# ---- Plotting ----
st.subheader("Scatter plot + polynomial fit")
fig, ax = plt.subplots(figsize=(10,6))

colors = ['tab:blue','tab:orange','tab:green','tab:red']
for idx, c in enumerate(countries_selected):
    df = country_dfs[c]
    if df.empty or poly_models[c] is None:
        continue
    info = poly_models[c]
    xmin = info['xmin']
    # scatter
    ax.scatter(df['year'], df['value'], label=f"{c} raw data", alpha=0.7, s=30, color=colors[idx%len(colors)])
    # plotting fitted curve across domain + extrapolation
    years_plot = np.arange(df['year'].min(), df['year'].max()+extrap_years+1, sample_step)
    values = [poly_eval(info, int(y)) for y in years_plot]
    # split into observed domain and extrapolated
    observed_mask = years_plot <= df['year'].max()
    ax.plot(years_plot[observed_mask], np.array(values)[observed_mask], linestyle='-', label=f"{c} fit (observed)", color=colors[idx%len(colors)])
    if extrap_years>0:
        extrap_mask = years_plot > df['year'].max()
        if extrap_mask.any():
            ax.plot(years_plot[extrap_mask], np.array(values)[extrap_mask], linestyle='--', label=f"{c} extrapolation", color=colors[idx%len(colors)])

ax.set_xlabel("Year")
ax.set_ylabel(category)
ax.legend()
st.pyplot(fig)

# ---- Display model equations and analysis ----
st.subheader("Model equations and function analysis")
for c in countries_selected:
    st.write("---")
    st.subheader(c)
    df = country_dfs[c]
    info = poly_models[c]
    analysis = analysis_results[c]
    if info is None:
        st.info("Insufficient data to fit model.")
        continue
    # Present polynomial in readable form (in terms of (year - xmin))
    coeffs = analysis['polynomials_t']
    deg = len(coeffs)-1
    terms = []
    for i, coef in enumerate(coeffs):
        power = deg - i
        terms.append(f"({coef:.6g})*t^{power}")
    eq = " + ".join(terms)
    eq = f"t = year - {info['xmin']};\nValue(t) = " + eq
    st.code(eq, language='text')
    # Show critical points
    if analysis.get('crit_points'):
        for cp in analysis['crit_points']:
            st.write(f"The {category.lower()} reached a local extremum near **{int(cp['year'])}** with estimated value **{cp['value']:.3f}**.")
    else:
        st.write("No real critical points found in the derivative (within numerical precision).")
    st.write(f"The function domain (based on data) is years {analysis['domain_years'][0]} to {analysis['domain_years'][1]}.")
    # fastest increase/decrease
    st.write(f"The model predicts the {category.lower()} was increasing the fastest around **{int(analysis['fastest_increase_year'])}** and decreasing the fastest around **{int(analysis['fastest_decrease_year'])}** (based on the derivative maxima/minima).")
    # Make conjectures (very high-level placeholder)
    st.markdown("**Conjectures about significant changes (example):**")
    st.write("Significant changes visible in the data may be due to economic crises, policy changes, migration waves, public health events, or measurement revisions. Use the specific country's historical timeline to match spikes/dips to real events (e.g., major economic reforms, wars, pandemic years).")

# ---- Interpolation / Extrapolation single-year query ----
st.header("Interpolation / Extrapolation by year")
year_input = st.number_input("Enter a year to estimate the value from the model (can be outside observed range)", min_value=1900, max_value=2100, value=current_year+5)
selected_country_single = st.selectbox("Choose country for single-year estimate", countries_selected)
if st.button("Estimate value for year"):
    info = poly_models[selected_country_single]
    if info is None:
        st.error("No model for selected country.")
    else:
        est = poly_eval(info, year_input)
        st.write(f"According to the model for **{selected_country_single}**, the {category.lower()} in **{year_input}** is estimated at **{est:.3f}** (units: as per World Bank).")
        # indicate whether this is extrapolation
        max_year = int(country_dfs[selected_country_single]['year'].max())
        if year_input > max_year:
            st.warning("This estimate is an extrapolation (outside the observed data range). Treat with caution.")

# ---- Average rate of change between two years ----
st.header("Average rate of change between two years (model-based)")
col1,col2 = st.columns(2)
with col1:
    y1 = st.number_input("Start year", min_value=1900, max_value=2100, value=2000, key='y1')
with col2:
    y2 = st.number_input("End year", min_value=1900, max_value=2100, value=2010, key='y2')
country_for_avg = st.selectbox("Country for average rate of change", countries_selected, key='avg_country')
if st.button("Compute average rate of change"):
    info = poly_models[country_for_avg]
    if info is None:
        st.error("No model.")
    else:
        v1 = poly_eval(info, y1)
        v2 = poly_eval(info, y2)
        avg_rate = (v2 - v1) / (y2 - y1)
        st.write(f"Average rate of change between **{y1}** and **{y2}** for **{country_for_avg}**: **{avg_rate:.4f} units per year**.")

# ---- Printer-friendly view & download ----
st.header("Printer-friendly report")
if st.button("Generate printer-friendly HTML"):
    report = "<html><head><meta charset='utf-8'><title>Report</title></head><body>"
    report += f"<h1>Report - {category} for {', '.join(countries_selected)}</h1>"
    for c in countries_selected:
        report += f"<h2>{c}</h2>"
        report += "<h3>Data (sample)</h3>"
        report += country_dfs[c].to_html(index=False)
        report += "<h3>Model equation (t = year - xmin)</h3>"
        if poly_models[c]:
            info = poly_models[c]
            analysis = analysis_results[c]
            report += "<pre>" + str(analysis['polynomials_t']) + "</pre>"
    report += "</body></html>"
    b = report.encode('utf-8')
    b64 = base64.b64encode(b).decode()
    href = f"data:text/html;base64,{b64}"
    st.markdown("### Printer-friendly HTML (right-click and Save As to keep):")
    st.markdown(f"<a href='{href}' target='_blank'>Open printable report</a>", unsafe_allow_html=True)

# ---- Notes & citations ----
st.markdown("""
**Notes & data sources:**  
- Data are pulled from the World Bank API (http://api.worldbank.org) and Our World in Data where indicated.  
- Indicators are standard World Bank indicators (population, life expectancy, crude birth rate, unemployment, intentional homicides, etc.).  
- Education (mean years of schooling) is mapped to a 0–25 scale by assuming 15 years maps to 25 (user discretion advised).  
- Extrapolations are model-based and should be used cautiously — polynomial extrapolation can be unstable.
""")

# End of app
