import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path

st.set_page_config(page_title="Real Dataset EDA | Customer Intelligence", page_icon="📊", layout="wide")

PURPLE = "#9b5cff"
PINK = "#e879f9"
CYAN = "#22d3ee"
DARK = "#0b1020"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background: radial-gradient(circle at 85% 0%, #30205c 0%, #111629 36%, #090d19 78%); color: #f8f7ff; }
.block-container { padding-top: 1.1rem; max-width: 1500px; }
header[data-testid="stHeader"] { background: transparent; }
.hero { padding: 1.5rem 1.8rem; border-radius: 22px; background: linear-gradient(110deg,rgba(30,35,59,.96),rgba(37,22,73,.83)); border: 1px solid rgba(190,160,255,.28); box-shadow: 0 16px 45px rgba(0,0,0,.28); margin-bottom: 1rem; }
.kicker { color:#c9a7ff; font-size:.85rem; font-weight:700; letter-spacing:1.5px; text-transform:uppercase; }
.hero h1 { font-size: clamp(2.2rem,4vw,3.7rem); line-height:1.05; margin:.45rem 0; font-weight:900; color:#fff; }
.hero h1 span { color:#b58aff; }
.hero p { color:#d7d7e8; font-size:1.05rem; margin:0; }
.panel { background:linear-gradient(145deg,rgba(40,46,68,.88),rgba(24,28,48,.92)); border:1px solid rgba(193,174,255,.22); border-radius:18px; padding:1rem 1.15rem; box-shadow:0 10px 30px rgba(0,0,0,.20); }
.panel h3 { margin:.1rem 0 .75rem; color:#e4c2ff; font-size:1.12rem; }
.metric { background:rgba(39,45,70,.86); border:1px solid rgba(180,150,255,.22); border-radius:14px; padding:1rem; }
.metric-label { color:#b9bfd3; font-size:.82rem; }
.metric-value { color:#fff; font-size:1.7rem; font-weight:800; margin-top:.2rem; }
div[data-testid="stMetric"] { background:rgba(39,45,70,.86); border:1px solid rgba(180,150,255,.22); padding:14px 16px; border-radius:14px; }
div[data-testid="stMetricLabel"] { color:#c5c8da; }
div[data-testid="stMetricValue"] { color:white; }
section[data-testid="stSidebar"] { background:linear-gradient(180deg,#17172d,#101525); border-right:1px solid rgba(180,150,255,.2); }
section[data-testid="stSidebar"] * { color:#f5f1ff; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:#20243b; border-radius:10px 10px 0 0; padding:10px 16px; }
.stTabs [aria-selected="true"] { background:#6336a8 !important; }
div[data-testid="stDataFrame"] { border:1px solid rgba(190,160,255,.2); border-radius:12px; }
.small-note { color:#aeb4c9; font-size:.85rem; }
hr { border-color:rgba(190,160,255,.2); }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_default():
    return pd.read_csv(Path(__file__).parent / "data" / "Mall_Customers.csv")

def card(title, body):
    st.markdown(f'<div class="panel"><h3>{title}</h3>{body}</div>', unsafe_allow_html=True)

def chart_theme(fig, height=340):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=18,r=18,t=48,b=18),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#f3f0ff"),
        title_font=dict(size=16, color="#f1e7ff"),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(gridcolor="rgba(190,190,220,.12)", zerolinecolor="rgba(190,190,220,.15)")
    fig.update_yaxes(gridcolor="rgba(190,190,220,.12)", zerolinecolor="rgba(190,190,220,.15)")
    return fig

st.markdown("""
<div class="hero">
  <div class="kicker">▮ Data Science Learning Series &nbsp; / &nbsp; Exploratory Data Analysis</div>
  <h1>Real Dataset <span>EDA Project</span></h1>
  <p>A complete exploratory analysis of customer demographics, income and spending behaviour.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 📊 EDA Navigation")
    page = st.radio("Explore project", ["Overview", "Data Understanding", "Data Cleaning", "Univariate Analysis", "Bivariate Analysis", "Multivariate Analysis", "Customer Segmentation", "Key Insights"])
    st.markdown("---")
    st.markdown("### Dataset")
    uploaded = st.file_uploader("Upload your own CSV (optional)", type=["csv"])
    st.caption("Expected fields: Gender, Age, Annual Income (k$), Spending Score (1-100).")

try:
    data = pd.read_csv(uploaded) if uploaded is not None else load_default()
except Exception as e:
    st.error(f"Could not read the CSV: {e}")
    st.stop()

required = ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
missing = [c for c in required if c not in data.columns]
if missing:
    st.error("Your CSV is missing required columns: " + ", ".join(missing))
    st.stop()

# Keep the dashboard usable if the uploaded dataset contains nulls.
clean = data.copy()
for c in ["Age", "Annual Income (k$)", "Spending Score (1-100)"]:
    clean[c] = pd.to_numeric(clean[c], errors="coerce")
clean["Gender"] = clean["Gender"].astype("string").str.strip().str.title()
numeric_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
clean[numeric_cols] = clean[numeric_cols].fillna(clean[numeric_cols].median())
clean["Gender"] = clean["Gender"].fillna(clean["Gender"].mode().iloc[0] if not clean["Gender"].mode().empty else "Unknown")

# Shared chart data
gender_counts = clean["Gender"].value_counts().reset_index()
gender_counts.columns = ["Gender", "Customers"]
age_bins = pd.cut(clean["Age"], bins=[0,20,30,40,50,60,100], include_lowest=True)
age_counts = age_bins.value_counts().sort_index().reset_index()
age_counts.columns = ["Age group", "Customers"]
cluster_features = clean[["Annual Income (k$)", "Spending Score (1-100)"]]
scaled = StandardScaler().fit_transform(cluster_features)
k = st.sidebar.slider("K-Means clusters", 2, 8, 5) if page == "Customer Segmentation" else 5
km = KMeans(n_clusters=k, random_state=42, n_init=10)
clean["Cluster"] = km.fit_predict(scaled).astype(str)

if page == "Overview":
    a,b,c,d = st.columns(4)
    a.metric("Total customers", f"{len(clean):,}")
    b.metric("Average age", f"{clean.Age.mean():.1f} yrs")
    c.metric("Average income", f"${clean['Annual Income (k$)'].mean():.1f}k")
    d.metric("Average spending", f"{clean['Spending Score (1-100)'].mean():.1f}/100")
    left,right = st.columns([1,2])
    with left:
        card("🎯 Project Objective", "Explore customer data to discover demographic patterns, spending behaviour and meaningful customer groups.")
        card("🗂 Dataset", f"<b>Mall Customers Dataset</b><br>{len(clean)} rows × {len(data.columns)} columns<br><span class='small-note'>Customer demographics and spending behaviour</span>")
        card("🧭 Methodology", "01&nbsp; Data understanding<br>02&nbsp; Data cleaning & preparation<br>03&nbsp; Univariate analysis<br>04&nbsp; Bivariate analysis<br>05&nbsp; Multivariate analysis<br>06&nbsp; Insights & conclusion")
    with right:
        st.markdown('<div class="panel"><h3>📊 EDA – Key Visualizations & Insights</h3></div>', unsafe_allow_html=True)
        x,y,z = st.columns(3)
        with x:
            fig=px.pie(gender_counts,names="Gender",values="Customers",hole=.62,color_discrete_sequence=[PURPLE,PINK],title="Gender Distribution")
            fig.update_traces(textinfo="percent",textfont_size=13)
            st.plotly_chart(chart_theme(fig,280),use_container_width=True)
        with y:
            fig=px.histogram(clean,x="Age",nbins=12,title="Age Distribution",color_discrete_sequence=[PURPLE])
            st.plotly_chart(chart_theme(fig,280),use_container_width=True)
        with z:
            fig=px.scatter(clean,x="Annual Income (k$)",y="Spending Score (1-100)",color="Gender",color_discrete_sequence=[PURPLE,PINK],title="Income vs Spending")
            st.plotly_chart(chart_theme(fig,280),use_container_width=True)
        x,y=st.columns(2)
        with x:
            fig=px.box(clean,x="Gender",y="Spending Score (1-100)",color="Gender",color_discrete_sequence=[PURPLE,PINK],title="Spending Score by Gender")
            st.plotly_chart(chart_theme(fig,280),use_container_width=True)
        with y:
            fig=px.scatter(clean,x="Annual Income (k$)",y="Spending Score (1-100)",color="Cluster",color_discrete_sequence=["#facc15",PURPLE,CYAN,"#818cf8",PINK],title="Customer Segments (K-Means)")
            st.plotly_chart(chart_theme(fig,280),use_container_width=True)
        card("💡 Key Takeaway", "EDA reveals customer patterns and helps identify segments that can support more focused marketing and business decisions.")

elif page == "Data Understanding":
    st.subheader("🗂 Data Understanding")
    st.write("A first look at the dataset structure, sample records, data types and descriptive statistics.")
    st.dataframe(data.head(15), use_container_width=True, hide_index=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown("#### Dataset shape")
        st.write(f"**{data.shape[0]} rows × {data.shape[1]} columns**")
        st.markdown("#### Column data types")
        st.dataframe(data.dtypes.astype(str).rename("Data type"),use_container_width=True)
    with c2:
        st.markdown("#### Descriptive statistics")
        st.dataframe(clean.describe().T,use_container_width=True)
    st.markdown("#### Dataset dictionary")
    st.dataframe(pd.DataFrame({"Column":required,"Meaning":["Unique customer identifier","Customer gender","Customer age in years","Estimated annual income in thousands of dollars","Customer spending score from 1 to 100"]}),use_container_width=True,hide_index=True)

elif page == "Data Cleaning":
    st.subheader("🧹 Data Cleaning & Preparation")
    c1,c2,c3=st.columns(3)
    c1.metric("Missing values (raw)",int(data.isna().sum().sum()))
    c2.metric("Duplicate rows",int(data.duplicated().sum()))
    c3.metric("Missing values (cleaned)",int(clean.isna().sum().sum()))
    st.markdown("#### Missing values by column")
    st.dataframe(data.isna().sum().rename("Missing count").to_frame(),use_container_width=True)
    st.markdown("#### Cleaning steps applied")
    st.markdown("- Converted numeric analysis fields to numeric data types.\n- Filled missing numeric values with the column median.\n- Standardized gender text formatting and filled missing gender values with the mode.\n- Created a clean analysis copy while preserving the original uploaded data.")
    st.markdown("#### Cleaned data preview")
    st.dataframe(clean.drop(columns=["Cluster"]).head(20),use_container_width=True,hide_index=True)
    st.download_button("⬇ Download cleaned CSV",clean.drop(columns=["Cluster"]).to_csv(index=False).encode("utf-8"),"cleaned_mall_customers.csv","text/csv")

elif page == "Univariate Analysis":
    st.subheader("📈 Univariate Analysis")
    c1,c2=st.columns(2)
    with c1:
        fig=px.histogram(clean,x="Age",nbins=15,marginal="box",title="Age distribution",color_discrete_sequence=[PURPLE])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    with c2:
        fig=px.histogram(clean,x="Annual Income (k$)",nbins=15,marginal="box",title="Annual income distribution",color_discrete_sequence=[PINK])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    c1,c2=st.columns(2)
    with c1:
        fig=px.histogram(clean,x="Spending Score (1-100)",nbins=15,title="Spending score distribution",color_discrete_sequence=[CYAN])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    with c2:
        fig=px.bar(gender_counts,x="Gender",y="Customers",title="Customer count by gender",color="Gender",color_discrete_sequence=[PURPLE,PINK])
        st.plotly_chart(chart_theme(fig),use_container_width=True)

elif page == "Bivariate Analysis":
    st.subheader("🔎 Bivariate Analysis")
    c1,c2=st.columns(2)
    with c1:
        fig=px.scatter(clean,x="Age",y="Spending Score (1-100)",color="Gender",trendline="ols",title="Age vs spending score",color_discrete_sequence=[PURPLE,PINK])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    with c2:
        fig=px.scatter(clean,x="Annual Income (k$)",y="Spending Score (1-100)",color="Gender",trendline="ols",title="Income vs spending score",color_discrete_sequence=[PURPLE,PINK])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    c1,c2=st.columns(2)
    with c1:
        fig=px.box(clean,x="Gender",y="Spending Score (1-100)",color="Gender",title="Spending score by gender",color_discrete_sequence=[PURPLE,PINK])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    with c2:
        fig=px.box(clean,x=pd.cut(clean.Age,[0,25,35,45,55,100]),y="Annual Income (k$)",title="Income across age groups",color_discrete_sequence=[CYAN])
        st.plotly_chart(chart_theme(fig),use_container_width=True)
    st.write("Correlation between numeric variables")
    st.dataframe(clean[["Age","Annual Income (k$)","Spending Score (1-100)"]].corr().round(2),use_container_width=True)

elif page == "Multivariate Analysis":
    st.subheader("🧩 Multivariate Analysis")
    numeric=clean[["Age","Annual Income (k$)","Spending Score (1-100)"]]
    fig=px.imshow(numeric.corr(),text_auto=".2f",color_continuous_scale="Purples",title="Correlation heatmap")
    st.plotly_chart(chart_theme(fig,420),use_container_width=True)
    fig=px.scatter_3d(clean,x="Age",y="Annual Income (k$)",z="Spending Score (1-100)",color="Gender",color_discrete_sequence=[PURPLE,PINK],title="3D customer behaviour view")
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=600)
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Average customer metrics by gender")
    st.dataframe(clean.groupby("Gender")[numeric.columns].mean().round(2),use_container_width=True)

elif page == "Customer Segmentation":
    st.subheader("🎯 Customer Segmentation with K-Means")
    st.write("K-Means groups customers using annual income and spending score. Features are standardized before clustering.")
    fig=px.scatter(clean,x="Annual Income (k$)",y="Spending Score (1-100)",color="Cluster",hover_data=["CustomerID","Gender","Age"],color_discrete_sequence=["#facc15",PURPLE,CYAN,"#818cf8",PINK,"#fb7185","#34d399","#f97316"],title=f"Customer segments (k = {k})")
    st.plotly_chart(chart_theme(fig,520),use_container_width=True)
    st.markdown("#### Cluster profile")
    profile=clean.groupby("Cluster").agg(Customers=("CustomerID","count"),Average_Age=("Age","mean"),Average_Income=("Annual Income (k$)","mean"),Average_Spending=("Spending Score (1-100)","mean")).round(1)
    st.dataframe(profile,use_container_width=True)
    st.download_button("⬇ Download segmented customers",clean.to_csv(index=False).encode("utf-8"),"customer_segments.csv","text/csv")
    st.caption("Cluster numbers are labels, not rankings. Re-running K-Means may assign different numeric labels to similar groups.")

elif page == "Key Insights":
    st.subheader("💡 Key Insights & Conclusion")
    male_pct=(clean.Gender.eq("Male").mean()*100)
    age_group=clean.assign(AgeGroup=pd.cut(clean.Age,[0,20,40,60,100],labels=["Under 20","20–40","40–60","60+"])).AgeGroup.value_counts().idxmax()
    corr=clean["Annual Income (k$)"].corr(clean["Spending Score (1-100)"])
    st.markdown(f"""
    <div class="panel">
    <h3>📌 Findings from this dataset</h3>
    <ul>
    <li><b>Gender:</b> {male_pct:.1f}% of the records are male and {100-male_pct:.1f}% are female.</li>
    <li><b>Age:</b> The largest broad age band is <b>{age_group}</b>.</li>
    <li><b>Income and spending:</b> The Pearson correlation is <b>{corr:.2f}</b>; this describes linear association, not causation.</li>
    <li><b>Segmentation:</b> K-Means identifies groups with different income and spending patterns.</li>
    </ul>
    </div>
    """,unsafe_allow_html=True)
    st.markdown("#### Business applications")
    st.markdown("- Design targeted promotions for high-spending customer groups.\n- Develop engagement campaigns for customers with lower spending scores.\n- Compare segments to understand different customer needs.\n- Use additional data and validation before making operational decisions.")
    st.info("Conclusion: Exploratory Data Analysis turns raw customer records into understandable patterns. The findings are descriptive and should be validated with larger, current business data before making decisions.")

st.markdown("---")
st.markdown("<p class='small-note' style='text-align:center'>Real Dataset EDA Project · Built with Python, Streamlit, Pandas, Plotly & Scikit-learn</p>",unsafe_allow_html=True)
