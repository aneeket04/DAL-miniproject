import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, silhouette_score
import warnings
warnings.filterwarnings('ignore')

PURPLE = "#9D4EDD"
TEAL = "#00B8D4"

st.set_page_config(page_title="Retail Sales Analytics", page_icon="S", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #12081F; }
    [data-testid="stSidebar"] { background-color: #1A0F2E; }
    [data-testid="stMetric"] {
        background: #221333; border-radius: 10px; padding: 16px 12px;
        border-left: 4px solid #9D4EDD;
    }
    [data-testid="stMetricValue"] { color: #00B8D4; font-size: 26px; }
    [data-testid="stMetricLabel"] { color: #D4C5E8; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #221333; border-radius: 8px 8px 0 0; padding: 10px 20px;
        color: #D4C5E8; font-weight: 600;
    }
    .stTabs [aria-selected="true"] { background: #9D4EDD !important; color: white !important; }
    h1, h2, h3 { color: #F0E6FA !important; }
    .stMarkdown p, .stMarkdown li { color: #C8B8DC; }
    .stDivider { border-color: #2A1C3D !important; }
    .stSelectbox label, .stMultiSelect label, .stSlider label, .stRadio label { color: #D4C5E8 !important; }
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(34,19,51,0.8)",
    font=dict(color="#C8B8DC", family="Calibri"),
    xaxis=dict(gridcolor="#2A1C3D", zerolinecolor="#3A2C4D"),
    yaxis=dict(gridcolor="#2A1C3D", zerolinecolor="#3A2C4D"),
    margin=dict(l=40, r=20, t=50, b=40)
)

def styled_fig(fig):
    fig.update_layout(**PLOT_LAYOUT)
    return fig

@st.cache_data
def load_data():
    df = pd.read_csv("superstore.csv", encoding='latin-1')

    num_cols = df.select_dtypes(include='number').columns
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    cat_cols = df.select_dtypes(include='object').columns
    for c in cat_cols:
        mode_val = df[c].mode()
        if len(mode_val) > 0:
            df[c] = df[c].fillna(mode_val[0])

    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df['Ship Date'] = pd.to_datetime(df['Ship Date'])
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Quarter'] = df['Order Date'].dt.quarter

    df['profit_margin'] = df['Profit'] / (df['Sales'] + 1)
    df['is_profitable'] = (df['Profit'] > 0).astype(int)
    df['shipping_days'] = (df['Ship Date'] - df['Order Date']).dt.days

    def season(m):
        if m in [10,11,12]: return 'Q4_Holiday'
        if m in [7,8,9]: return 'Q3_BackToSchool'
        if m in [4,5,6]: return 'Q2_Spring'
        return 'Q1_Winter'
    df['order_season'] = df['Month'].apply(season)

    return df

df = load_data()

st.sidebar.markdown("### Retail Sales Analytics")
st.sidebar.markdown("Filters")
st.sidebar.markdown("---")

all_subcats = sorted(df['Sub-Category'].unique())
sel_subcats = st.sidebar.multiselect("Sub-Category", all_subcats, default=[])
df_f = df[df['Sub-Category'].isin(sel_subcats)] if sel_subcats else df.copy()

all_regions = sorted(df['Region'].unique())
sel_regions = st.sidebar.multiselect("Region", all_regions, default=[])
if sel_regions:
    df_f = df_f[df_f['Region'].isin(sel_regions)]

all_segments = sorted(df['Segment'].unique())
sel_segments = st.sidebar.multiselect("Segment", all_segments, default=[])
if sel_segments:
    df_f = df_f[df_f['Segment'].isin(sel_segments)]

year_min, year_max = int(df['Year'].min()), int(df['Year'].max())
year_range = st.sidebar.slider("Year Range", year_min, year_max, (year_min, year_max))
df_f = df_f[(df_f['Year'] >= year_range[0]) & (df_f['Year'] <= year_range[1])]

st.sidebar.markdown("---")
st.sidebar.markdown(f"Showing **{len(df_f):,}** / {len(df):,} orders")

if len(df_f) == 0:
    st.warning("No orders match the selected filters. Please adjust the filters in the sidebar.")
    st.stop()

st.markdown("# Retail Sales Analytics and Profit Forecasting Dashboard")
st.markdown("DAL Mini Project  |  Aditya Ravi  |  16014223004")
st.markdown("")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Orders", f"{len(df_f):,}")
c2.metric("Total Sales", f"${df_f['Sales'].sum()/1000:,.0f}K")
c3.metric("Total Profit", f"${df_f['Profit'].sum()/1000:,.0f}K")
c4.metric("Profit Margin", f"{df_f['profit_margin'].mean()*100:.1f}%")
c5.metric("Profitable", f"{df_f['is_profitable'].mean()*100:.0f}%")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs(["EDA and Box Plots", "Regression and Sampling",
                                         "Distributions and Inference", "Clustering", "Time Series"])

# ============ TAB 1 ============
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        cat_sales = df_f.groupby('Category')['Sales'].sum().sort_values(ascending=True)
        fig = px.bar(x=cat_sales.values, y=cat_sales.index, orientation='h',
                     color_discrete_sequence=[PURPLE],
                     title="Total Sales by Category", labels={'x': 'Sales ($)', 'y': 'Category'})
        st.plotly_chart(styled_fig(fig), use_container_width=True)
    with c2:
        reg_profit = df_f.groupby('Region')['Profit'].sum()
        fig = px.pie(values=reg_profit.values, names=reg_profit.index,
                     title="Total Profit by Region",
                     color_discrete_sequence=[PURPLE, TEAL, '#E74C3C', '#F39C12'])
        st.plotly_chart(styled_fig(fig), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.scatter(df_f, x='Sales', y='Profit', opacity=0.3,
                         color_discrete_sequence=[PURPLE], title="Sales vs Profit")
        fig.update_traces(marker=dict(size=4))
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(styled_fig(fig), use_container_width=True)
    with c2:
        fig = px.scatter(df_f, x='Discount', y='Profit', opacity=0.3,
                         color_discrete_sequence=[TEAL], title="Discount vs Profit")
        fig.update_traces(marker=dict(size=4))
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(styled_fig(fig), use_container_width=True)
    with c3:
        fig = px.scatter(df_f, x='Quantity', y='Sales', opacity=0.3,
                         color_discrete_sequence=['#16A085'], title="Quantity vs Sales")
        fig.update_traces(marker=dict(size=4))
        st.plotly_chart(styled_fig(fig), use_container_width=True)

    st.markdown("### Box Plot Analysis - Experiment 1")
    box_col = st.selectbox("Metric:", ['Sales', 'Profit', 'Quantity', 'Discount', 'profit_margin', 'shipping_days'])
    c1, c2 = st.columns(2)
    with c1:
        fig = px.box(df_f, y=box_col, color_discrete_sequence=[PURPLE], title=f"Box Plot - {box_col}")
        st.plotly_chart(styled_fig(fig), use_container_width=True)
    with c2:
        fig = px.box(df_f, x='Category', y=box_col, color='Category',
                     title=f"{box_col} by Category")
        fig.update_layout(showlegend=False)
        if box_col == 'Profit':
            fig.add_hline(y=0, line_dash="dash", line_color="red")
        st.plotly_chart(styled_fig(fig), use_container_width=True)

    Q1, Q3 = df_f[box_col].quantile(0.25), df_f[box_col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((df_f[box_col] < Q1 - 1.5 * IQR) | (df_f[box_col] > Q3 + 1.5 * IQR)).sum()
    st.markdown(f"**Five-Number Summary:** Min={df_f[box_col].min():.2f} | Q1={Q1:.2f} | "
                f"Median={df_f[box_col].median():.2f} | Q3={Q3:.2f} | Max={df_f[box_col].max():.2f} | "
                f"IQR={IQR:.2f} | Outliers: {outliers}")

# ============ TAB 2 ============
with tab2:
    st.markdown("### Regression Analysis - Experiment 2")
    fx = st.selectbox("Independent Variable:", ['Discount', 'Quantity', 'shipping_days', 'profit_margin'])
    fy = st.selectbox("Dependent Variable:", ['Profit', 'Sales'])

    df_r = df_f.dropna(subset=[fx, fy]).copy()
    df_r = df_r.replace([np.inf, -np.inf], np.nan).dropna(subset=[fx, fy])

    if len(df_r) > 10:
        X = df_r[[fx]].values
        y = df_r[fy].values
        lr = LinearRegression().fit(X, y)
        yp = lr.predict(X)

        c1, c2 = st.columns([2, 1])
        with c1:
            fig = px.scatter(x=X.flatten(), y=y, opacity=0.3, color_discrete_sequence=[PURPLE],
                             labels={'x': fx, 'y': fy}, title=f"Simple LR: {fx} to {fy}")
            xl = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
            fig.add_trace(go.Scatter(x=xl.flatten(), y=lr.predict(xl), mode='lines',
                                     line=dict(color=TEAL, width=3), name='Regression'))
            st.plotly_chart(styled_fig(fig), use_container_width=True)
        with c2:
            st.markdown("**Results**")
            st.metric("R-squared", f"{r2_score(y, yp):.4f}")
            st.metric("RMSE", f"{np.sqrt(mean_squared_error(y, yp)):.2f}")
            st.metric("MAE", f"{mean_absolute_error(y, yp):.2f}")
            st.metric("Coefficient", f"{lr.coef_[0]:.4f}")

    st.divider()
    st.markdown("### Sampling Techniques - Experiment 3")
    n_s = min(500, len(df_f) // 5)
    if n_s > 5:
        pop_mean = df_f['Sales'].mean()
        srs = df_f.sample(n=n_s, random_state=42)['Sales']
        k = max(1, len(df_f) // n_s)
        sys_s = df_f.iloc[3::k].head(n_s)['Sales']
        st.dataframe(pd.DataFrame({
            'Method': ['Population', 'Simple Random', 'Systematic'],
            'Mean': [pop_mean, srs.mean(), sys_s.mean()],
            'Std': [df_f['Sales'].std(), srs.std(), sys_s.std()],
            'N': [len(df_f), len(srs), len(sys_s)],
            'Error': [0, abs(srs.mean() - pop_mean), abs(sys_s.mean() - pop_mean)]
        }).style.format({'Mean': '{:.2f}', 'Std': '{:.2f}', 'Error': '{:.2f}'}), use_container_width=True)

# ============ TAB 3 ============
with tab3:
    st.markdown("### Probability Distribution - Experiment 5")
    c1, c2 = st.columns(2)
    with c1:
        pmf = df_f['Category'].value_counts(normalize=True)
        fig = px.bar(x=pmf.index.astype(str), y=pmf.values, color_discrete_sequence=[PURPLE],
                     title="PMF - Category", labels={'x': 'Category', 'y': 'P(X=k)'})
        st.plotly_chart(styled_fig(fig), use_container_width=True)
    with c2:
        sales_vals = df_f['Sales'].values
        log_sales = np.log1p(sales_vals)
        fig = px.histogram(log_sales, nbins=50, histnorm='probability density',
                           color_discrete_sequence=[PURPLE], title="PDF - log(Sales + 1) with Normal Fit")
        mu, sig = log_sales.mean(), log_sales.std()
        xr = np.linspace(log_sales.min(), log_sales.max(), 200)
        fig.add_trace(go.Scatter(x=xr, y=stats.norm.pdf(xr, mu, sig),
                                 mode='lines', line=dict(color=TEAL, width=2), name='Normal Fit'))
        st.plotly_chart(styled_fig(fig), use_container_width=True)

    st.markdown("### Statistical Properties - Experiment 6")
    sc = ['Sales', 'Profit', 'Quantity', 'Discount', 'profit_margin', 'shipping_days']
    st.dataframe(pd.DataFrame({
        'Mean': df_f[sc].mean(), 'Std Dev': df_f[sc].std(),
        'Skewness': df_f[sc].skew(), 'Kurtosis': df_f[sc].kurtosis()
    }).round(3), use_container_width=True)

    st.divider()
    st.markdown("### Correlation and Hypothesis Testing - Experiment 7")
    cc = ['Sales', 'Profit', 'Quantity', 'Discount', 'profit_margin', 'shipping_days']
    corr_data = df_f[cc].replace([np.inf, -np.inf], np.nan).dropna()
    if len(corr_data) > 1:
        fig = px.imshow(corr_data.corr(), text_auto='.2f', color_continuous_scale='PuOr_r',
                        aspect='auto', title="Pearson Correlation Heatmap", zmin=-1, zmax=1)
        st.plotly_chart(styled_fig(fig), use_container_width=True)

    try:
        sales_clean = df_f['Sales'].replace([np.inf, -np.inf], np.nan).dropna()
        disc_clean = df_f['Discount'].replace([np.inf, -np.inf], np.nan).dropna()
        prof_clean = df_f['Profit'].replace([np.inf, -np.inf], np.nan).dropna()
        common_idx = sales_clean.index.intersection(disc_clean.index).intersection(prof_clean.index)
        if len(common_idx) > 2:
            t1, p1 = stats.ttest_1samp(sales_clean.loc[common_idx], 200)
            rv, pv = stats.pearsonr(disc_clean.loc[common_idx], prof_clean.loc[common_idx])
            st.dataframe(pd.DataFrame({
                'Test': ['One-Sample t-test (mu=200)', 'Pearson (Discount vs Profit)'],
                't / r': [f"{t1:.4f}", f"{rv:.4f}"],
                'p-value': [f"{p1:.6f}", f"{pv:.6f}"],
                'Decision': ['REJECT H0' if p1 < 0.05 else 'FAIL TO REJECT',
                             'Significant' if pv < 0.05 else 'Not Significant']
            }), use_container_width=True)
    except Exception:
        st.info("Insufficient data for hypothesis testing")

# ============ TAB 4 ============
with tab4:
    st.markdown("### K-Means Clustering of Sub-Categories - Experiment 4")
    st.markdown("Sub-categories are aggregated by mean metrics, then clustered.")

    cf = ['Sales', 'Profit', 'Quantity', 'Discount', 'profit_margin']
    subcat_profile = df_f.groupby('Sub-Category').agg({
        'Sales': 'sum', 'Profit': 'sum', 'Quantity': 'sum',
        'Discount': 'mean', 'profit_margin': 'mean'
    })

    if len(subcat_profile) >= 3:
        Xs = StandardScaler().fit_transform(subcat_profile)
        if np.isfinite(Xs).all():
            n_k = st.slider("Number of Clusters (K)", 2, min(8, len(subcat_profile) - 1), 4)
            try:
                km = KMeans(n_clusters=n_k, random_state=42, n_init=10)
                lbl = km.fit_predict(Xs)
                pca = PCA(n_components=2)
                Xp = pca.fit_transform(Xs)

                fig = px.scatter(x=Xp[:, 0], y=Xp[:, 1], color=lbl.astype(str),
                                 title=f"K-Means (K={n_k}) - PCA of Sub-Categories",
                                 labels={'color': 'Cluster',
                                         'x': f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',
                                         'y': f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)'},
                                 hover_name=subcat_profile.index)
                fig.update_traces(marker=dict(size=12))
                st.plotly_chart(styled_fig(fig), use_container_width=True)

                prof = subcat_profile.copy()
                prof['Cluster'] = lbl
                st.dataframe(prof.groupby('Cluster').mean().round(1), use_container_width=True)

                if len(subcat_profile) >= n_k + 1:
                    st.markdown(f"**Silhouette Score:** {silhouette_score(Xs, lbl):.4f}")
                    st.markdown("**Sub-categories per cluster:**")
                    for c in range(n_k):
                        items = prof[prof['Cluster'] == c].index.tolist()
                        st.markdown(f"- **C{c}** ({len(items)}): {', '.join(items)}")
            except Exception:
                st.error("Clustering failed. Try adjusting filters.")
    else:
        st.info(f"Need at least 3 sub-categories (have {len(subcat_profile)})")

# ============ TAB 5 ============
with tab5:
    st.markdown("### Time Series Analysis - Experiment 8")

    metric = st.radio("Metric:", ['Sales', 'Profit'], horizontal=True)
    granularity = st.radio("Granularity:", ['Monthly', 'Quarterly'], horizontal=True)

    ts_df = df_f.set_index('Order Date')
    freq = 'ME' if granularity == 'Monthly' else 'QE'
    ts = ts_df[metric].resample(freq).sum().dropna()

    if len(ts) > 0:
        fig = px.line(x=ts.index, y=ts.values, markers=True, color_discrete_sequence=[PURPLE],
                      title=f"{granularity} Total {metric} (2014-2017)",
                      labels={'x': 'Date', 'y': f'{metric} ($)'})
        st.plotly_chart(styled_fig(fig), use_container_width=True)

        period = 12 if granularity == 'Monthly' else 4

        if len(ts) >= 2 * period:
            try:
                from statsmodels.tsa.seasonal import seasonal_decompose
                from statsmodels.tsa.stattools import adfuller

                decomp = seasonal_decompose(ts, model='additive', period=period)
                fig = make_subplots(rows=4, cols=1, shared_xaxes=True,
                                    subplot_titles=["Observed", "Trend", "Seasonal", "Residual"],
                                    vertical_spacing=0.06)
                fig.add_trace(go.Scatter(x=ts.index, y=decomp.observed,
                                          line=dict(color=PURPLE, width=1.5)), row=1, col=1)
                trend_clean = decomp.trend.dropna()
                fig.add_trace(go.Scatter(x=trend_clean.index, y=trend_clean.values,
                                          line=dict(color=TEAL, width=1.5)), row=2, col=1)
                fig.add_trace(go.Scatter(x=ts.index, y=decomp.seasonal,
                                          line=dict(color='#f39c12', width=1.5)), row=3, col=1)
                resid_clean = decomp.resid.dropna()
                fig.add_trace(go.Scatter(x=resid_clean.index, y=resid_clean.values,
                                          line=dict(color='#95A5A6', width=1)), row=4, col=1)
                fig.update_layout(height=650, showlegend=False,
                                   title_text=f"{metric} Time Series Decomposition")
                st.plotly_chart(styled_fig(fig), use_container_width=True)

                try:
                    adf = adfuller(ts.values)
                    st.markdown(f"**ADF Test:** Statistic = {adf[0]:.4f}, p-value = {adf[1]:.6f} "
                                f"- Series is {'Stationary' if adf[1] < 0.05 else 'Non-Stationary'}")
                except Exception:
                    pass
            except Exception:
                st.info("Decomposition not available.")
        else:
            st.info(f"Only {len(ts)} points. Need {2*period}+ for decomposition.")
    else:
        st.info("No data available for selected filters.")

st.divider()
st.caption("DAL Mini Project  |  Aditya Ravi  |  16014223004  |  TY AIDS B2  |  2025-26")
