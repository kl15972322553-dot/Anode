import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.special import gammaln
from scipy.stats import norm

st.set_page_config(
    page_title="负极碾压厚度过程数据分析看板",
    layout="wide",
)

st.title("负极碾压厚度数据分析与过程能力报告")


def c4_factor(n: int) -> float:
    """计算控制图无偏常量 c4(n)"""
    if n <= 1:
        return 1.0
    log_c4 = (
        0.5 * math.log(2.0 / (n - 1.0))
        + gammaln(n / 2.0)
        - gammaln((n - 1.0) / 2.0)
    )
    return math.exp(log_c4)


def filter_6sigma(
    df: pd.DataFrame,
    zone_cols: list[str],
    sigma_k: float = 6.0,
    mode: str = "per_col",
    iterative: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按总体列 ±k*sigma 剔除包含超限值的整行数据"""
    clean_df = df.copy()
    while True:
        mask = pd.Series(True, index=clean_df.index)
        if mode == "per_col":
            for col in zone_cols:
                s = clean_df[col].dropna()
                if len(s) > 1:
                    mean_val = s.mean()
                    std_val = s.std(ddof=1)
                    if std_val > 0:
                        lower = mean_val - sigma_k * std_val
                        upper = mean_val + sigma_k * std_val
                        mask &= clean_df[col].isna() | (
                            (clean_df[col] >= lower) & (clean_df[col] <= upper)
                        )
        else:
            vals = clean_df[zone_cols].to_numpy(dtype=float).ravel()
            vals = vals[~np.isnan(vals)]
            if len(vals) > 1:
                mean_val = float(np.mean(vals))
                std_val = float(np.std(vals, ddof=1))
                if std_val > 0:
                    lower = mean_val - sigma_k * std_val
                    upper = mean_val + sigma_k * std_val
                    for col in zone_cols:
                        mask &= clean_df[col].isna() | (
                            (clean_df[col] >= lower) & (clean_df[col] <= upper)
                        )

        next_df = clean_df[mask]
        if not iterative or len(next_df) == len(clean_df):
            clean_df = next_df
            break
        clean_df = next_df

    removed_df = df.loc[~df.index.isin(clean_df.index)]
    return clean_df, removed_df


def apply_y_axis(
    fig: go.Figure,
    y_min: float | None,
    y_max: float | None,
    dtick: float = 0.0,
) -> go.Figure:
    """应用纵坐标范围与刻度间隔"""
    yaxis_kwargs: dict = {}
    if y_min is not None and y_max is not None:
        if y_min >= y_max:
            st.warning("注意：纵坐标下限大于或等于上限，已自动回退为默认范围。")
        else:
            yaxis_kwargs["range"] = [float(y_min), float(y_max)]
            yaxis_kwargs["autorange"] = False
    if dtick and dtick > 0:
        yaxis_kwargs["dtick"] = float(dtick)
    if yaxis_kwargs:
        fig.update_yaxes(**yaxis_kwargs)
    return fig


# ---------------- 侧边栏配置 ----------------
st.sidebar.header("1. 上传数据与筛选设置")
uploaded_file = st.sidebar.file_uploader(
    "上传 Excel 文件 (.xlsx / .xls)", type=["xlsx", "xls"]
)

if uploaded_file is None:
    st.info("请在左侧边栏上传包含 `分区数据1` ~ `分区数据10` 的 Excel 文件以生成图表。")
    st.stop()

xls = pd.ExcelFile(uploaded_file)
sheet_name = st.sidebar.selectbox("选择工作表 (Sheet)", xls.sheet_names)
raw_df = pd.read_excel(uploaded_file, sheet_name=sheet_name)

# 自动识别分区列
default_zone_cols = [
    c for c in raw_df.columns if str(c).startswith("分区数据")
]
if not default_zone_cols:
    default_zone_cols = list(raw_df.select_dtypes(include=[np.number]).columns[:10])

zone_cols = st.sidebar.multiselect(
    "选择分区数据列",
    options=list(raw_df.columns),
    default=default_zone_cols,
)

if not zone_cols:
    st.error("请至少选择一个分区数据列。")
    st.stop()

# 批次/膜卷可选过滤
if "产品批次" in raw_df.columns:
    batches = ["全部"] + sorted(raw_df["产品批次"].dropna().astype(str).unique().tolist())
    selected_batch = st.sidebar.selectbox("按产品批次筛选（可选）", batches)
    if selected_batch != "全部":
        raw_df = raw_df[raw_df["产品批次"].astype(str) == selected_batch]

st.sidebar.subheader("2. 6σ 异常值剔除规则")
sigma_mode = st.sidebar.radio(
    "总体标准差计算口径",
    options=["per_col", "pooled"],
    format_func=lambda x: "各分区列独立计算 6σ（推荐）" if x == "per_col" else "所有分区合并计算总体 6σ",
)
sigma_k = st.sidebar.number_input("Sigma 倍数", min_value=1.0, max_value=10.0, value=6.0, step=0.5)
iterative_filter = st.sidebar.checkbox(
    "启用迭代剔除（防止极端异常值拉高初始 σ）", value=False
)

# 转换数值类型
for col in zone_cols:
    raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

clean_df, removed_df = filter_6sigma(
    raw_df,
    zone_cols=zone_cols,
    sigma_k=sigma_k,
    mode=sigma_mode,
    iterative=iterative_filter,
)
clean_df = clean_df.reset_index(drop=True)

if len(clean_df) < 2:
    st.error("剔除后剩余有效数据不足 2 行，无法绘图，请调整筛选条件。")
    st.stop()

# 规格上下限与目标值自动读取（取众数，允许手动微调）
default_usl = float(clean_df["规格上限"].mode().iloc[0]) if "规格上限" in clean_df.columns and not clean_df["规格上限"].dropna().empty else 66.0
default_lsl = float(clean_df["规格下限"].mode().iloc[0]) if "规格下限" in clean_df.columns and not clean_df["规格下限"].dropna().empty else 63.0
default_target = float(clean_df["目标值"].mode().iloc[0]) if "目标值" in clean_df.columns and not clean_df["目标值"].dropna().empty else (default_usl + default_lsl) / 2.0

st.sidebar.subheader("3. 规格限设置 (USL / LSL)")
usl = st.sidebar.number_input("规格上限 (USL)", value=default_usl, step=0.1, format="%.3f")
lsl = st.sidebar.number_input("规格下限 (LSL)", value=default_lsl, step=0.1, format="%.3f")
target_val = st.sidebar.number_input("目标值 / 紫线参考线", value=default_target, step=0.1, format="%.3f")

# 计算各图默认纵坐标范围，供手动调节参考
zone_all_vals = clean_df[zone_cols].to_numpy(dtype=float).ravel()
zone_all_vals = zone_all_vals[~np.isnan(zone_all_vals)]
default_thick_min = float(np.floor(min(float(np.min(zone_all_vals)), lsl) - 0.5)) if len(zone_all_vals) > 0 else lsl - 2.0
default_thick_max = float(np.ceil(max(float(np.max(zone_all_vals)), usl) + 0.5)) if len(zone_all_vals) > 0 else usl + 2.0

row_means_pre = clean_df[zone_cols].mean(axis=1).dropna()
counts_pre, _ = np.histogram(row_means_pre, bins="auto")
default_freq_max = float(np.ceil(max(int(counts_pre.max()) if len(counts_pre) > 0 else 10, 5) * 1.15))

st.sidebar.subheader("4. 图像纵坐标 (Y 轴) 调节")
y_mode = st.sidebar.radio(
    "纵坐标调节方式",
    options=["auto", "unified", "per_chart"],
    format_func=lambda x: {
        "auto": "自动适应",
        "unified": "统一手动设置（图 1 & 图 3 厚度轴）",
        "per_chart": "各图独立设置",
    }[x],
)

preset = st.sidebar.selectbox(
    "厚度纵坐标快捷预设（适用于手动模式）",
    options=["保持当前输入", "常规区间 (57 ~ 68)", "规格附近放大 (62 ~ 67)"],
)
if preset == "常规区间 (57 ~ 68)":
    preset_min, preset_max = 57.0, 68.0
elif preset == "规格附近放大 (62 ~ 67)":
    preset_min, preset_max = 62.0, 67.0
else:
    preset_min, preset_max = default_thick_min, default_thick_max

y1_min = y1_max = None
y2_min = y2_max = None
y3_min = y3_max = None
dtick_thick = 0.0
dtick_freq = 0.0

if y_mode == "unified":
    u_col1, u_col2 = st.sidebar.columns(2)
    y1_min = u_col1.number_input("统一 Y 轴下限", value=float(preset_min), step=0.5, format="%.2f", key="u_ymin")
    y1_max = u_col2.number_input("统一 Y 轴上限", value=float(preset_max), step=0.5, format="%.2f", key="u_ymax")
    y3_min, y3_max = y1_min, y1_max
    dtick_thick = st.sidebar.number_input("厚度轴刻度间隔 (0=自动)", min_value=0.0, value=0.0, step=0.5, format="%.2f", key="u_dtick")

elif y_mode == "per_chart":
    with st.sidebar.expander("图 1（By 序号）Y 轴", expanded=True):
        c1, c2 = st.columns(2)
        y1_min = c1.number_input("图1 下限", value=float(preset_min), step=0.5, format="%.2f", key="f1_ymin")
        y1_max = c2.number_input("图1 上限", value=float(preset_max), step=0.5, format="%.2f", key="f1_ymax")
        dtick_thick = st.number_input("图1 刻度间隔 (0=自动)", min_value=0.0, value=0.0, step=0.5, format="%.2f", key="f1_dtick")

    with st.sidebar.expander("图 2（过程能力报告频数）Y 轴", expanded=False):
        c1, c2 = st.columns(2)
        y2_min = c1.number_input("图2 频数下限", min_value=0.0, value=0.0, step=5.0, format="%.1f", key="f2_ymin")
        y2_max = c2.number_input("图2 频数上限", min_value=1.0, value=default_freq_max, step=5.0, format="%.1f", key="f2_ymax")
        dtick_freq = st.number_input("图2 刻度间隔 (0=自动)", min_value=0.0, value=0.0, step=5.0, format="%.1f", key="f2_dtick")

    with st.sidebar.expander("图 3（分区箱线图）Y 轴", expanded=True):
        c1, c2 = st.columns(2)
        y3_min = c1.number_input("图3 下限", value=float(preset_min), step=0.5, format="%.2f", key="f3_ymin")
        y3_max = c2.number_input("图3 上限", value=float(preset_max), step=0.5, format="%.2f", key="f3_ymax")
        if y_mode == "per_chart" and dtick_thick == 0.0:
            dtick_thick = st.number_input("图3 刻度间隔 (0=自动)", min_value=0.0, value=0.0, step=0.5, format="%.2f", key="f3_dtick")

# 顶部数据清洗概览
m1, m2, m3, m4 = st.columns(4)
m1.metric("原始总行数", f"{len(raw_df)}")
m2.metric(f"超出 {sigma_k:g}σ 剔除行数", f"{len(removed_df)}")
m3.metric("有效保留行数 (N)", f"{len(clean_df)}")
m4.metric("规格范围 (LSL ~ USL)", f"{lsl:g} ~ {usl:g}")

with st.expander(f"查看被剔除的 {len(removed_df)} 行异常数据"):
    if removed_df.empty:
        st.write("当前口径下无超出阈值的异常行。")
    else:
        st.dataframe(removed_df, use_container_width=True)

# ==============================================================================
# 图 1：负极碾压厚度数据 By 序号
# ==============================================================================
st.markdown("---")
st.subheader("一、 负极碾压厚度数据 By 序号")

palette = [
    "#4472C4", "#ED7D31", "#A5A5A5", "#FFC000", "#5B9BD5",
    "#70AD47", "#264478", "#9E480E", "#636363", "#997300",
]
x_seq = np.arange(1, len(clean_df) + 1)

fig1 = go.Figure()
for idx, col in enumerate(zone_cols):
    fig1.add_trace(
        go.Scatter(
            x=x_seq,
            y=clean_df[col],
            mode="lines+markers",
            name=col,
            line=dict(color=palette[idx % len(palette)], width=1.3),
            marker=dict(size=5),
            connectgaps=False,
        )
    )

fig1.add_hline(
    y=usl,
    line_dash="dash",
    line_color="red",
    line_width=1.8,
    annotation_text=f"规格上限 ({usl:g})",
    annotation_position="top left",
)
fig1.add_hline(
    y=lsl,
    line_dash="dash",
    line_color="red",
    line_width=1.8,
    annotation_text=f"规格下限 ({lsl:g})",
    annotation_position="bottom left",
)

fig1.update_layout(
    title=dict(text="负极碾压厚度数据By序号", x=0.5, font=dict(size=18)),
    xaxis_title="序号",
    yaxis_title="厚度",
    height=520,
    template="plotly_white",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
)
fig1 = apply_y_axis(fig1, y1_min, y1_max, dtick=dtick_thick)
st.plotly_chart(fig1, use_container_width=True)

# ==============================================================================
# 图 2：平均值 的过程能力报告（Minitab 风格）
# ==============================================================================
st.markdown("---")
st.subheader("二、 平均值 的过程能力报告")

row_means = clean_df[zone_cols].mean(axis=1).dropna()
n_samples = len(row_means)
sample_mean = float(row_means.mean())
std_overall = float(row_means.std(ddof=1))

sub_stds = []
c4_list = []
for _, r in clean_df[zone_cols].iterrows():
    vals = r.dropna().to_numpy(dtype=float)
    if len(vals) >= 2:
        sub_stds.append(np.std(vals, ddof=1))
        c4_list.append(c4_factor(len(vals)))

if sub_stds:
    s_bar = float(np.mean(sub_stds))
    c4_avg = float(np.mean(c4_list))
    std_within = s_bar / c4_avg
else:
    mr = np.abs(np.diff(row_means.to_numpy()))
    std_within = float(np.mean(mr) / 1.128) if len(mr) > 0 else std_overall

pp = (usl - lsl) / (6.0 * std_overall) if std_overall > 0 else np.nan
ppl = (sample_mean - lsl) / (3.0 * std_overall) if std_overall > 0 else np.nan
ppu = (usl - sample_mean) / (3.0 * std_overall) if std_overall > 0 else np.nan
ppk = min(ppl, ppu)

cp = (usl - lsl) / (6.0 * std_within) if std_within > 0 else np.nan
cpl = (sample_mean - lsl) / (3.0 * std_within) if std_within > 0 else np.nan
cpu = (usl - sample_mean) / (3.0 * std_within) if std_within > 0 else np.nan
cpk = min(cpl, cpu)

ppm_obs_low = float((row_means < lsl).mean() * 1e6)
ppm_obs_high = float((row_means > usl).mean() * 1e6)
ppm_obs_tot = ppm_obs_low + ppm_obs_high

ppm_ov_low = float(norm.cdf((lsl - sample_mean) / std_overall) * 1e6) if std_overall > 0 else 0.0
ppm_ov_high = float((1.0 - norm.cdf((usl - sample_mean) / std_overall)) * 1e6) if std_overall > 0 else 0.0
ppm_ov_tot = ppm_ov_low + ppm_ov_high

ppm_wi_low = float(norm.cdf((lsl - sample_mean) / std_within) * 1e6) if std_within > 0 else 0.0
ppm_wi_high = float((1.0 - norm.cdf((usl - sample_mean) / std_within)) * 1e6) if std_within > 0 else 0.0
ppm_wi_tot = ppm_wi_low + ppm_wi_high

col_left, col_mid, col_right = st.columns([1.1, 2.6, 1.1])

with col_left:
    st.markdown("**过程数据**")
    proc_df = pd.DataFrame(
        {
            "指标": ["规格下限", "目标值", "规格上限", "样本均值", "样本 N", "标准差（整体）", "标准差（组内）"],
            "数值": [
                f"{lsl:g}",
                f"{target_val:g}",
                f"{usl:g}",
                f"{sample_mean:.4f}",
                f"{n_samples}",
                f"{std_overall:.5f}",
                f"{std_within:.6f}",
            ],
        }
    )
    st.dataframe(proc_df, hide_index=True, use_container_width=True)

with col_mid:
    fig2 = go.Figure()
    counts, bin_edges = np.histogram(row_means, bins="auto")
    bin_width = float(bin_edges[1] - bin_edges[0]) if len(bin_edges) > 1 else 0.2
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    fig2.add_trace(
        go.Bar(
            x=bin_centers,
            y=counts,
            width=bin_width * 0.95,
            name="样本直方图",
            marker_color="#7AA6D8",
            marker_line_color="#4A6B8C",
            marker_line_width=1,
        )
    )

    x_min = min(float(row_means.min()), lsl) - 0.3
    x_max = max(float(row_means.max()), usl) + 0.3
    x_grid = np.linspace(x_min, x_max, 300)

    if std_overall > 0:
        y_overall = norm.pdf(x_grid, loc=sample_mean, scale=std_overall) * n_samples * bin_width
        fig2.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_overall,
                mode="lines",
                name="整体",
                line=dict(color="#9E1B1B", width=2.2),
            )
        )

    if std_within > 0:
        y_within = norm.pdf(x_grid, loc=sample_mean, scale=std_within) * n_samples * bin_width
        fig2.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_within,
                mode="lines",
                name="组内",
                line=dict(color="#4A4A4A", width=2.0, dash="dash"),
            )
        )

    fig2.add_vline(
        x=lsl,
        line_dash="dash",
        line_color="#C00000",
        line_width=1.6,
        annotation_text="规格下限",
        annotation_position="top",
    )
    fig2.add_vline(
        x=usl,
        line_dash="dash",
        line_color="#C00000",
        line_width=1.6,
        annotation_text="规格上限",
        annotation_position="top",
    )

    fig2.update_layout(
        title=dict(text="平均值 的过程能力报告", x=0.5, font=dict(size=18)),
        xaxis_title="平均值",
        yaxis_title="频数",
        height=430,
        template="plotly_white",
        bargap=0.02,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig2 = apply_y_axis(fig2, y2_min, y2_max, dtick=dtick_freq)
    st.plotly_chart(fig2, use_container_width=True)

with col_right:
    st.markdown("**整体能力**")
    ov_df = pd.DataFrame(
        {
            "指数": ["Pp", "PPL", "PPU", "Ppk"],
            "值": [f"{pp:.2f}", f"{ppl:.2f}", f"{ppu:.2f}", f"{ppk:.2f}"],
        }
    )
    st.dataframe(ov_df, hide_index=True, use_container_width=True)

    st.markdown("**潜在（组内）能力**")
    wi_df = pd.DataFrame(
        {
            "指数": ["Cp", "CPL", "CPU", "Cpk"],
            "值": [f"{cp:.2f}", f"{cpl:.2f}", f"{cpu:.2f}", f"{cpk:.2f}"],
        }
    )
    st.dataframe(wi_df, hide_index=True, use_container_width=True)

st.markdown("**性能 (PPM)**")
ppm_df = pd.DataFrame(
    {
        "指标": ["PPM < 规格下限", "PPM > 规格上限", "合计 PPM"],
        "观测": [f"{ppm_obs_low:.2f}", f"{ppm_obs_high:.2f}", f"{ppm_obs_tot:.2f}"],
        "预期 整体": [f"{ppm_ov_low:.2f}", f"{ppm_ov_high:.2f}", f"{ppm_ov_tot:.2f}"],
        "预期 组内": [f"{ppm_wi_low:.2f}", f"{ppm_wi_high:.2f}", f"{ppm_wi_tot:.2f}"],
    }
)
st.dataframe(ppm_df, hide_index=True, use_container_width=True)

# ==============================================================================
# 图 3：负极碾压分区数据 By NIR后极片厚度（箱线图）
# ==============================================================================
st.markdown("---")
st.subheader("三、 负极碾压分区数据 By NIR后极片厚度")

fig3 = go.Figure()
for col in zone_cols:
    fig3.add_trace(
        go.Box(
            y=clean_df[col].dropna(),
            name=col,
            boxpoints="outliers",
            marker=dict(color="#111111", size=5),
            line=dict(color="#444444", width=1.3),
            fillcolor="rgba(255,255,255,0.85)",
        )
    )

fig3.add_hline(
    y=usl,
    line_dash="dash",
    line_color="#C00000",
    line_width=1.8,
    annotation_text=f"规格上限 ({usl:g})",
    annotation_position="top right",
)
fig3.add_hline(
    y=target_val,
    line_dash="dash",
    line_color="#8000FF",
    line_width=1.8,
    annotation_text=f"mean/目标 ({target_val:g})",
    annotation_position="top left",
)
fig3.add_hline(
    y=lsl,
    line_dash="dash",
    line_color="#C00000",
    line_width=1.8,
    annotation_text=f"规格下限 ({lsl:g})",
    annotation_position="bottom right",
)

fig3.update_layout(
    title=dict(text="负极碾压分区数据By NIR后极片厚度", x=0.5, font=dict(size=18)),
    xaxis_title="X 分组",
    yaxis_title="厚度",
    height=520,
    template="plotly_white",
    showlegend=False,
)
fig3 = apply_y_axis(fig3, y3_min, y3_max, dtick=dtick_thick)
st.plotly_chart(fig3, use_container_width=True)

# 提供清洗后数据导出
st.markdown("---")
csv_bytes = clean_df.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    label="下载剔除 6σ 异常行后的完整数据 (CSV)",
    data=csv_bytes,
    file_name="cleaned_rolling_thickness.csv",
    mime="text/csv",
)