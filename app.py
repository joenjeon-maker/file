"""
고객 이탈 예측 + 쿠폰 ROI 시뮬레이터
AI Business Challenge 2027

- 데이터: Kaggle 'Telco Customer Churn' (IBM Sample Data, 7,043 고객 / 20개 변수)
- 구성: 비즈니스 개요 / 데이터 탐색 / 예측 모델 / 쿠폰 ROI 시뮬레이터
- 실행: streamlit run app.py
"""
import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# 0. 기본 설정
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Churn Guard | 이탈 예측 & 쿠폰 ROI",
                   page_icon="🛡️", layout="wide")

PASSWORD = "kmis"
_BASE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATES = [os.path.join(_BASE, "Telco-Customer-Churn.csv"),
               os.path.join(_BASE, "data", "Telco-Customer-Churn.csv")]
DATA_PATH = next((p for p in _CANDIDATES if os.path.isfile(p)), _CANDIDATES[0])
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
       "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
       "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
       "Contract", "PaperlessBilling", "PaymentMethod"]
FEATURES = NUM + CAT
KO = {
    "tenure": "가입 기간(개월)", "MonthlyCharges": "월 요금($)",
    "TotalCharges": "누적 요금($)", "gender": "성별",
    "SeniorCitizen": "고령 고객", "Partner": "배우자 유무",
    "Dependents": "부양가족 유무", "PhoneService": "전화 서비스",
    "MultipleLines": "다중 회선", "InternetService": "인터넷 서비스",
    "OnlineSecurity": "온라인 보안", "OnlineBackup": "온라인 백업",
    "DeviceProtection": "기기 보호", "TechSupport": "기술 지원",
    "StreamingTV": "TV 스트리밍", "StreamingMovies": "영화 스트리밍",
    "Contract": "계약 유형", "PaperlessBilling": "전자 청구서",
    "PaymentMethod": "결제 수단",
}
BLUE, RED, GRAY = "#2563EB", "#EF4444", "#94A3B8"

st.markdown("""
<style>
.block-container {padding-top: 2rem;}
div[data-testid="stMetric"] {background:#F8FAFC; border:1px solid #E2E8F0;
    padding:14px 18px; border-radius:12px;}
.hero {background:linear-gradient(135deg,#1E3A8A,#2563EB); color:white;
    padding:28px 32px; border-radius:16px; margin-bottom:18px;}
.hero h1 {color:white; margin:0 0 6px 0; font-size:2rem;}
.hero p {margin:0; opacity:.92; font-size:1.02rem;}
.tip {background:#EFF6FF; border-left:4px solid #2563EB; padding:12px 16px;
    border-radius:6px; margin:8px 0;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 1. 비밀번호 인증
# ----------------------------------------------------------------------------
def check_password() -> bool:
    if st.session_state.get("auth"):
        return True
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown("## 🛡️ Churn Guard")
        st.caption("고객 이탈 예측 & 쿠폰 ROI 시뮬레이터 · AI Business Challenge 2027")
        with st.form("login"):
            pw = st.text_input("비밀번호", type="password")
            ok = st.form_submit_button("입장", width="stretch")
        if ok:
            if pw == PASSWORD:
                st.session_state["auth"] = True
                st.rerun()
            else:
                st.error("비밀번호가 올바르지 않습니다.")
    return False


if not check_password():
    st.stop()


# ----------------------------------------------------------------------------
# 2. 데이터 / 모델
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)
    return df


def make_pipeline(kind: str) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
    if kind == "gb":
        clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                             max_iter=200, random_state=42)
    else:
        clf = LogisticRegression(max_iter=2000)
    return Pipeline([("pre", pre), ("clf", clf)])


@st.cache_resource(show_spinner=False)
def train_models():
    df = load_data()
    X, y = df[FEATURES], df["ChurnFlag"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    names = {"lr": "로지스틱 회귀", "gb": "Gradient Boosting"}
    test_prob, rows = {}, []
    eval_models = {}
    for k, nm in names.items():
        pipe = make_pipeline(k).fit(X_tr, y_tr)
        pr = pipe.predict_proba(X_te)[:, 1]
        test_prob[k] = pr
        eval_models[k] = pipe
        rows.append({"모델": nm, "AUC": roc_auc_score(y_te, pr),
                     "정확도": accuracy_score(y_te, pr >= .5),
                     "정밀도": precision_score(y_te, pr >= .5),
                     "재현율": recall_score(y_te, pr >= .5),
                     "F1": f1_score(y_te, pr >= .5)})
    comp = pd.DataFrame(rows)
    best = "gb" if comp.loc[1, "AUC"] >= comp.loc[0, "AUC"] else "lr"

    # 시뮬레이션용: 5-fold Out-of-Fold 예측 확률 (과적합 방지)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    oof = cross_val_predict(make_pipeline(best), X, y, cv=cv,
                            method="predict_proba")[:, 1]

    # 변수 중요도 (Permutation Importance, 테스트셋)
    imp = permutation_importance(eval_models[best], X_te, y_te, scoring="roc_auc",
                                 n_repeats=5, random_state=42)
    imp_df = (pd.DataFrame({"변수": [KO[f] for f in FEATURES],
                            "중요도": imp.importances_mean})
              .sort_values("중요도", ascending=False))

    final = make_pipeline(best).fit(X, y)   # 개별 고객 예측용 (전체 데이터 학습)
    return dict(best=best, names=names, comp=comp, y_te=y_te.values,
                test_prob=test_prob, oof=oof, imp=imp_df, final=final)


with st.spinner("데이터와 모델을 준비하는 중입니다..."):
    try:
        df = load_data()
        M = train_models()
    except FileNotFoundError:
        st.error("data/Telco-Customer-Churn.csv 파일을 찾을 수 없습니다.")
        st.stop()

df = df.copy()
df["이탈확률"] = M["oof"]


# ----------------------------------------------------------------------------
# 3. 시뮬레이션 로직
# ----------------------------------------------------------------------------
def retention_effect(d: float, r_max: float) -> float:
    """할인율 d에 따른 이탈 감소율 r(d): 할인이 클수록 효과가 커지되 점차 포화."""
    return r_max * (1 - math.exp(-d / 0.15))


def customer_gain(p, m_charge, d, r_max, margin, coupon_m, life_m, fixed):
    """고객별 쿠폰 발송의 기대 순이익($).
    방어 이익 = 이탈 감소 확률 × 월요금 × 마진율 × 추가 유지 기간
    할인 비용 = (잔존 확률) × 월요금 × 할인율 × 쿠폰 적용 기간 + 발송 고정비
    """
    r = retention_effect(d, r_max)
    benefit = p * r * m_charge * margin * life_m
    cost = (1 - p * r) * m_charge * d * coupon_m + fixed
    return benefit, cost


def simulate(d, r_max, margin, coupon_m, life_m, fixed, target_pct, rule):
    p, mc = df["이탈확률"].values, df["MonthlyCharges"].values
    ben, cost = customer_gain(p, mc, d, r_max, margin, coupon_m, life_m, fixed)
    net = ben - cost
    score = p if rule == "이탈 위험도 순" else net
    order = np.argsort(-score)
    k = max(1, math.ceil(len(df) * target_pct / 100))
    sel = order[:k]
    return dict(order=order, sel=sel, ben=ben, cost=cost, net=net,
                cum_net=np.cumsum(net[order]),
                saved=float((p * retention_effect(d, r_max))[sel].sum()))


# ----------------------------------------------------------------------------
# 4. 사이드바
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ Churn Guard")
    page = st.radio("메뉴", ["① 비즈니스 개요", "② 데이터 탐색",
                             "③ 이탈 예측 모델", "④ 쿠폰 ROI 시뮬레이터"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("**데이터 출처**  \nKaggle · Telco Customer Churn (IBM Sample Data)")
    st.caption(f"고객 {len(df):,}명 · 변수 {len(FEATURES)}개")
    if st.button("로그아웃", width="stretch"):
        st.session_state["auth"] = False
        st.rerun()


# ----------------------------------------------------------------------------
# 5. 페이지 1: 비즈니스 개요
# ----------------------------------------------------------------------------
if page == "① 비즈니스 개요":
    st.markdown("""
    <div class="hero"><h1>🛡️ Churn Guard</h1>
    <p>누구에게, 얼마를 할인해야 가장 이익일까? — 이탈 예측 AI와 쿠폰 ROI 시뮬레이터로
    <b>'감'이 아닌 '데이터'로 고객을 지킵니다.</b></p></div>""",
                unsafe_allow_html=True)

    churned = df[df["ChurnFlag"] == 1]
    risky = df[df["이탈확률"] >= 0.5]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("전체 고객", f"{len(df):,}명")
    c2.metric("이탈률", f"{df['ChurnFlag'].mean():.1%}")
    c3.metric("이탈로 인한 월 매출 손실", f"${churned['MonthlyCharges'].sum():,.0f}")
    c4.metric("연간 환산 손실", f"${churned['MonthlyCharges'].sum() * 12:,.0f}")

    st.write("")
    a, b, c = st.columns(3)
    with a, st.container(border=True):
        st.markdown("#### 1️⃣ 문제")
        st.write("통신사는 신규 고객 확보보다 **기존 고객 유지**가 훨씬 저렴합니다. "
                 "그러나 전 고객에게 쿠폰을 뿌리면 이탈 의사가 없던 고객에게도 "
                 "할인이 나가 **수익이 깎입니다.**")
    with b, st.container(border=True):
        st.markdown("#### 2️⃣ 해결")
        st.write("머신러닝으로 고객별 **이탈 확률**을 예측하고, 쿠폰의 비용과 효과를 "
                 "반영한 **기대 순이익**을 계산해 최적의 대상·할인율을 제안합니다.")
    with c, st.container(border=True):
        st.markdown("#### 3️⃣ 가치")
        st.write("마케팅 예산을 **이탈 위험이 높고 수익성이 있는 고객**에게 집중해 "
                 "ROI를 극대화하고, 예측 근거를 설명해 현업이 바로 실행할 수 있습니다.")

    st.write("")
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("현재 고객의 이탈 위험 분포")
        tier = pd.cut(df["이탈확률"], [0, .2, .5, .8, 1.0],
                      labels=["안전 (<20%)", "주의 (20~50%)", "위험 (50~80%)",
                              "고위험 (80%+)"], include_lowest=True)
        t = tier.value_counts().sort_index().reset_index()
        t.columns = ["위험 등급", "고객 수"]
        fig = px.bar(t, x="위험 등급", y="고객 수", text="고객 수",
                     color="위험 등급",
                     color_discrete_sequence=["#22C55E", "#FACC15", "#F97316", RED])
        fig.update_layout(showlegend=False, height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("이 앱으로 할 수 있는 일")
        st.markdown("""
- **② 데이터 탐색** : 어떤 고객이 떠나는지 한눈에 파악
- **③ 이탈 예측 모델** : 모델 성능 확인, 개별 고객의 이탈 확률과 **이탈 사유** 진단
- **④ 쿠폰 ROI 시뮬레이터** : 할인율·대상 범위를 바꿔보며 **순이익 최대화 전략** 탐색
""")
        st.markdown(f"""<div class="tip">💡 이탈 확률 50% 이상 고객은
        <b>{len(risky):,}명</b>이며, 이들의 월 매출은
        <b>${risky['MonthlyCharges'].sum():,.0f}</b> 입니다.</div>""",
                    unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# 6. 페이지 2: 데이터 탐색
# ----------------------------------------------------------------------------
elif page == "② 데이터 탐색":
    st.title("📊 데이터 탐색 (EDA)")
    st.caption("어떤 특성의 고객이 더 많이 떠나는지 살펴봅니다.")
    t1, t2, t3 = st.tabs(["범주형 변수별 이탈률", "가입 기간·요금", "원본 데이터"])

    with t1:
        col = st.selectbox("변수 선택", CAT, index=CAT.index("Contract"),
                           format_func=lambda x: KO[x])
        g = (df.groupby(col)["ChurnFlag"].agg(["mean", "count"]).reset_index()
             .rename(columns={"mean": "이탈률", "count": "고객 수"}))
        fig = px.bar(g, x=col, y="이탈률", text=g["이탈률"].map("{:.1%}".format),
                     hover_data=["고객 수"], color="이탈률",
                     color_continuous_scale=["#93C5FD", RED],
                     labels={col: KO[col]})
        fig.add_hline(y=df["ChurnFlag"].mean(), line_dash="dash", line_color=GRAY,
                      annotation_text="전체 평균")
        fig.update_layout(yaxis_tickformat=".0%", height=420,
                          coloraxis_showscale=False)
        st.plotly_chart(fig, width="stretch")
        top = g.sort_values("이탈률", ascending=False).iloc[0]
        st.markdown(f"""<div class="tip">💡 <b>{KO[col]}</b> 중 이탈률이 가장 높은
        그룹은 <b>{top[col]}</b>({top['이탈률']:.1%}) 입니다.</div>""",
                    unsafe_allow_html=True)

    with t2:
        c1, c2 = st.columns(2)
        lab = df.assign(상태=df["Churn"].map({"Yes": "이탈", "No": "유지"}))
        with c1:
            fig = px.histogram(lab, x="tenure", color="상태", barmode="overlay",
                               nbins=36, opacity=.7,
                               color_discrete_map={"이탈": RED, "유지": BLUE},
                               labels={"tenure": "가입 기간(개월)"})
            fig.update_layout(title="가입 기간 분포", height=380)
            st.plotly_chart(fig, width="stretch")
        with c2:
            fig = px.box(lab, x="상태", y="MonthlyCharges", color="상태",
                         color_discrete_map={"이탈": RED, "유지": BLUE},
                         labels={"MonthlyCharges": "월 요금($)"})
            fig.update_layout(title="월 요금 분포", height=380, showlegend=False)
            st.plotly_chart(fig, width="stretch")
        st.markdown("""<div class="tip">💡 이탈 고객은 <b>가입 초기</b>에 집중되고
        <b>월 요금이 더 높은</b> 경향이 있습니다.</div>""", unsafe_allow_html=True)

    with t3:
        st.dataframe(df.drop(columns=["ChurnFlag", "이탈확률"]).head(200),
                     width="stretch", height=420)
        st.caption("상위 200행만 표시합니다. 출처: Kaggle Telco Customer Churn")


# ----------------------------------------------------------------------------
# 7. 페이지 3: 이탈 예측 모델
# ----------------------------------------------------------------------------
elif page == "③ 이탈 예측 모델":
    st.title("🤖 이탈 예측 모델")
    best = M["best"]
    t1, t2, t3 = st.tabs(["모델 성능", "중요 변수", "개별 고객 진단"])

    with t1:
        st.markdown("##### 모델 비교 (테스트셋 20%, 기준 임계값 0.5)")
        comp = M["comp"].copy()
        st.dataframe(comp.style.format({c: "{:.3f}" for c in comp.columns[1:]})
                     .highlight_max(subset=comp.columns[1:], color="#DBEAFE"),
                     width="stretch", hide_index=True)
        st.caption(f"최종 선택 모델: **{M['names'][best]}** (AUC 기준)")

        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            for k, nm in M["names"].items():
                fpr, tpr, _ = roc_curve(M["y_te"], M["test_prob"][k])
                fig.add_scatter(x=fpr, y=tpr, name=nm, mode="lines")
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="무작위",
                            line=dict(dash="dash", color=GRAY))
            fig.update_layout(title="ROC Curve", height=380,
                              xaxis_title="False Positive Rate",
                              yaxis_title="True Positive Rate")
            st.plotly_chart(fig, width="stretch")
        with c2:
            th = st.slider("분류 임계값 (이 값 이상이면 '이탈 예상')", 0.1, 0.9,
                           0.4, 0.05)
            pred = M["test_prob"][best] >= th
            cm = confusion_matrix(M["y_te"], pred)
            fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                            x=["유지 예측", "이탈 예측"], y=["실제 유지", "실제 이탈"])
            fig.update_layout(height=290, coloraxis_showscale=False,
                              margin=dict(t=10, b=10))
            st.plotly_chart(fig, width="stretch")
            m1, m2, m3 = st.columns(3)
            m1.metric("정밀도", f"{precision_score(M['y_te'], pred):.1%}")
            m2.metric("재현율", f"{recall_score(M['y_te'], pred):.1%}")
            m3.metric("F1", f"{f1_score(M['y_te'], pred):.2f}")
        st.markdown("""<div class="tip">💡 임계값을 낮추면 더 많은 이탈 고객을 찾지만(재현율↑)
        불필요한 쿠폰 대상도 늘어납니다(정밀도↓). 최적점은 ④ 시뮬레이터가 비용까지 반영해
        찾아줍니다.</div>""", unsafe_allow_html=True)

    with t2:
        imp = M["imp"].head(10).iloc[::-1]
        fig = px.bar(imp, x="중요도", y="변수", orientation="h",
                     color="중요도", color_continuous_scale=["#BFDBFE", BLUE])
        fig.update_layout(height=430, coloraxis_showscale=False,
                          title="이탈 예측에 영향이 큰 변수 TOP 10 (Permutation Importance)",
                          xaxis_title="변수를 섞었을 때 AUC 하락폭")
        st.plotly_chart(fig, width="stretch")

    with t3:
        st.markdown("##### 고객 정보를 입력하면 이탈 확률과 그 이유를 알려드립니다.")
        base = {c: df[c].mode()[0] for c in CAT}
        base.update({c: float(df[c].median()) for c in NUM})
        row = dict(base)
        key_cat = ["Contract", "InternetService", "TechSupport", "OnlineSecurity",
                   "PaymentMethod", "PaperlessBilling"]
        c1, c2, c3 = st.columns(3)
        row["tenure"] = c1.slider(KO["tenure"], 0, 72, 6)
        row["MonthlyCharges"] = c2.slider(KO["MonthlyCharges"], 18.0, 120.0, 80.0, 0.5)
        row["Contract"] = c3.selectbox(KO["Contract"], sorted(df["Contract"].unique()))
        cols = st.columns(4)
        for i, f in enumerate(key_cat[1:]):
            row[f] = cols[i % 4].selectbox(KO[f], sorted(df[f].unique()),
                                           index=sorted(df[f].unique()).index(base[f]))
        with st.expander("상세 정보 입력 (선택)"):
            rest = [f for f in CAT if f not in key_cat]
            cols = st.columns(4)
            for i, f in enumerate(rest):
                opts = sorted(df[f].unique())
                row[f] = cols[i % 4].selectbox(KO[f], opts, index=opts.index(base[f]),
                                               key=f"adv_{f}")
        row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
        x = pd.DataFrame([row])[FEATURES]
        p = float(M["final"].predict_proba(x)[0, 1])

        # 개별 설명: 각 변수를 평균적 고객 값으로 바꿨을 때 확률 변화량
        base_row = dict(base)
        base_row["TotalCharges"] = base_row["tenure"] * base_row["MonthlyCharges"]
        contrib = []
        for f in FEATURES:
            x2 = x.copy()
            x2[f] = base_row[f]
            contrib.append((KO[f], p - float(M["final"].predict_proba(x2)[0, 1])))
        cdf = (pd.DataFrame(contrib, columns=["변수", "영향"])
               .assign(abs_=lambda d: d["영향"].abs())
               .sort_values("abs_", ascending=False).head(8).iloc[::-1])

        g1, g2 = st.columns([1, 1.3])
        with g1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100,
                number={"suffix": "%"}, title={"text": "이탈 확률"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1E293B"},
                       "steps": [{"range": [0, 20], "color": "#BBF7D0"},
                                 {"range": [20, 50], "color": "#FEF08A"},
                                 {"range": [50, 80], "color": "#FDBA74"},
                                 {"range": [80, 100], "color": "#FCA5A5"}]}))
            fig.update_layout(height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")
            if p >= .8:
                st.error("🚨 고위험 고객 — 즉시 맞춤 쿠폰·상담 연결을 권장합니다.")
            elif p >= .5:
                st.warning("⚠️ 위험 고객 — 장기 약정 전환 쿠폰을 제안해보세요.")
            elif p >= .2:
                st.info("🔎 주의 고객 — 서비스 만족도 점검과 부가서비스 안내가 적절합니다.")
            else:
                st.success("✅ 안전 고객 — 별도의 할인 없이 유지해도 좋습니다.")
        with g2:
            fig = px.bar(cdf, x="영향", y="변수", orientation="h",
                         color=cdf["영향"] > 0,
                         color_discrete_map={True: RED, False: BLUE})
            fig.update_layout(showlegend=False, height=340,
                              title="이탈 확률에 영향을 준 요인 (빨강=위험↑, 파랑=위험↓)",
                              xaxis_title="평균 고객 대비 확률 변화량",
                              xaxis_tickformat="+.0%")
            st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------------------------
# 8. 페이지 4: 쿠폰 ROI 시뮬레이터
# ----------------------------------------------------------------------------
else:
    st.title("💰 쿠폰 ROI 시뮬레이터")
    st.caption("가정을 조정하면서 '누구에게 얼마를 줄 때' 순이익이 최대가 되는지 찾아보세요.")

    with st.container(border=True):
        st.markdown("##### ⚙️ 시나리오 설정")
        c1, c2, c3 = st.columns(3)
        d = c1.slider("할인율", 5, 50, 15, 5, format="%d%%") / 100
        target_pct = c1.slider("타깃 범위 (상위 %)", 5, 100, 30, 5, format="%d%%")
        coupon_m = c2.slider("쿠폰 적용 기간(개월)", 1, 12, 6)
        life_m = c2.slider("방어 성공 시 추가 유지 기간(개월)", 6, 48, 24)
        margin = c3.slider("고객 마진율", 10, 90, 50, 5, format="%d%%") / 100
        r_max = c3.slider("최대 이탈 방지 효과", 10, 80, 40, 5, format="%d%%") / 100
        c4, c5 = st.columns(2)
        fixed = c4.number_input("고객당 발송 고정비($)", 0.0, 20.0, 1.0, 0.5)
        rule = c5.radio("타깃 선정 기준", ["이탈 위험도 순", "기대 순이익 순"],
                        horizontal=True, index=1)

    res = simulate(d, r_max, margin, coupon_m, life_m, fixed, target_pct, rule)
    sel = res["sel"]
    ben, cost = res["ben"][sel].sum(), res["cost"][sel].sum()
    net = ben - cost
    roi = net / cost if cost > 0 else 0
    all_net = res["net"].sum()   # 전 고객 일괄 발송

    st.write("")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("쿠폰 대상 고객", f"{len(sel):,}명")
    m2.metric("방어 예상 고객", f"{res['saved']:,.0f}명")
    m3.metric("기대 방어 이익", f"${ben:,.0f}")
    m4.metric("쿠폰 비용", f"${cost:,.0f}")
    m5.metric("순이익 / ROI", f"${net:,.0f}", f"ROI {roi:.0%}")
    diff = net - all_net
    st.markdown(f"""<div class="tip">💡 전 고객에게 일괄 발송하면 순이익이
    <b>${all_net:,.0f}</b> 이지만, 이 전략은 <b>${net:,.0f}</b> 로
    <b>${diff:,.0f}</b> {'더 높습니다' if diff >= 0 else '낮습니다'}.</div>""",
                unsafe_allow_html=True)

    # 최적 전략 탐색 (할인율 × 타깃 범위)
    discounts = np.arange(5, 55, 5)
    targets = np.arange(5, 105, 5)
    grid = np.zeros((len(discounts), len(targets)))
    n = len(df)
    for i, dd in enumerate(discounts):
        r_ = simulate(dd / 100, r_max, margin, coupon_m, life_m, fixed, 100, rule)
        cum = r_["cum_net"]
        for j, tp in enumerate(targets):
            grid[i, j] = cum[max(1, math.ceil(n * tp / 100)) - 1]
    bi, bj = np.unravel_index(grid.argmax(), grid.shape)

    t1, t2, t3 = st.tabs(["📈 타깃 범위별 순이익", "🔥 최적 전략 탐색", "📋 쿠폰 대상 명단"])

    with t1:
        cum = res["cum_net"]
        xs = np.arange(1, n + 1) / n * 100
        fig = go.Figure()
        fig.add_scatter(x=xs, y=cum, mode="lines", name="누적 순이익",
                        line=dict(color=BLUE, width=3), fill="tozeroy",
                        fillcolor="rgba(37,99,235,.10)")
        k_opt = int(cum.argmax())
        fig.add_scatter(x=[xs[k_opt]], y=[cum[k_opt]], mode="markers+text",
                        name="최적 지점", marker=dict(size=13, color=RED),
                        text=[f"최적 {xs[k_opt]:.0f}% · ${cum[k_opt]:,.0f}"],
                        textposition="top center")
        fig.add_vline(x=target_pct, line_dash="dash", line_color=GRAY,
                      annotation_text="현재 설정")
        fig.update_layout(height=420, xaxis_title="타깃 범위 (상위 % 고객)",
                          yaxis_title="누적 기대 순이익($)",
                          title=f"현재 할인율 {d:.0%} · {rule}")
        st.plotly_chart(fig, width="stretch")
        st.caption("대상을 늘릴수록 한계 이익이 줄다가, 어느 순간부터는 오히려 손해가 됩니다.")

    with t2:
        fig = px.imshow(grid, x=[f"{t}%" for t in targets],
                        y=[f"{x}%" for x in discounts], aspect="auto",
                        color_continuous_scale="RdYlGn", origin="lower",
                        labels=dict(x="타깃 범위(상위 %)", y="할인율",
                                    color="순이익($)"))
        fig.add_scatter(x=[f"{targets[bj]}%" for bj in [bj]],
                        y=[f"{discounts[bi]}%"], mode="markers",
                        marker=dict(size=16, color="black", symbol="star"),
                        name="최적")
        fig.update_layout(height=470, title="할인율 × 타깃 범위별 기대 순이익")
        st.plotly_chart(fig, width="stretch")
        st.success(f"⭐ **최적 전략** : 할인율 **{discounts[bi]}%**, 상위 **{targets[bj]}%** "
                   f"고객 타깃 → 기대 순이익 **${grid[bi, bj]:,.0f}**")

    with t3:
        out = df.iloc[sel][["customerID", "tenure", "Contract", "MonthlyCharges",
                            "이탈확률"]].copy()
        out["기대 순이익($)"] = res["net"][sel]
        out = out.rename(columns={"customerID": "고객ID", "tenure": "가입기간",
                                  "Contract": "계약", "MonthlyCharges": "월요금($)"})
        out = out.sort_values("기대 순이익($)", ascending=False)
        st.dataframe(out.style.format({"이탈확률": "{:.1%}", "기대 순이익($)": "{:,.1f}",
                                       "월요금($)": "{:.1f}"}),
                     width="stretch", height=420, hide_index=True)
        st.download_button("⬇️ 대상 명단 CSV 다운로드",
                           out.to_csv(index=False).encode("utf-8-sig"),
                           "coupon_targets.csv", "text/csv")

    with st.expander("📘 계산 방식 (가정)"):
        st.markdown("""
- **이탈 방지 효과** r(d) = 최대효과 × (1 − e^(−할인율/0.15)) : 할인이 클수록 효과가 커지나 점차 포화
- **방어 이익** = 이탈확률 × r(d) × 월요금 × 마진율 × 추가 유지 기간
- **쿠폰 비용** = (1 − 이탈확률 × r(d)) × 월요금 × 할인율 × 쿠폰 기간 + 발송 고정비
- **순이익** = 방어 이익 − 쿠폰 비용 (이탈확률은 5-fold Out-of-Fold 예측값 사용)
- 효과·마진·기간은 **가정값**이며, 실제 적용 시 A/B 테스트로 보정해야 합니다.
""")
