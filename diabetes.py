import streamlit as st
import pandas as pd
import joblib

# 모델 & 스케일러 불러오기
log_model_eng = joblib.load("diabetes_model.pkl")
scaler = joblib.load("diabetes_scaler.pkl")

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(
    page_title="당뇨 예측 프로그램",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 당뇨 예측 프로그램")
st.markdown("생활 정보를 입력하면 당뇨 여부를 예측합니다.")

st.divider()

# 입력창
col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("임신횟수", min_value=0, step=1)
    glucose = st.number_input("혈당", min_value=0.0)
    bp = st.number_input("혈압", min_value=0.0)
    skin = st.number_input("피부두께", min_value=0.0)

with col2:
    insulin = st.number_input("인슐린", min_value=0.0)
    bmi = st.number_input("체질량지수(BMI)", min_value=0.0)
    dpf = st.number_input("가족력", min_value=0.0)
    age = st.number_input("나이", min_value=0, step=1)

st.divider()

# 예측 버튼
if st.button("🔍 당뇨 예측하기", use_container_width=True):

    # 사용자 입력 데이터
    input_data = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=[
            '임신횟수',
            '혈당',
            '혈압',
            '피부두께',
            '인슐린',
            '체질량지수',
            '가족력',
            '나이'
        ]
    )

    # 파생 변수 생성
    input_data['비만위험'] = (input_data['체질량지수'] >= 30).astype(int)
    input_data['고혈당'] = (input_data['혈당'] >= 140).astype(int)
    input_data['고령'] = (input_data['나이'] >= 50).astype(int)
    input_data['대사위험'] = (
        (input_data['체질량지수'] >= 25).astype(int)
        + (input_data['혈당'] >= 130).astype(int)
    )

    # 스케일링
    input_scaled = scaler.transform(input_data)

    # 예측
    predicted = log_model_eng.predict(input_scaled)
    prob = log_model_eng.predict_proba(input_scaled)

    diabetes_prob = prob[0][1] * 100

    st.subheader("📊 예측 결과")

    if predicted[0] == 1:
        st.error("당뇨 가능성이 높습니다.")
    else:
        st.success("정상 가능성이 높습니다.")

    st.metric(
        label="당뇨 확률",
        value=f"{diabetes_prob:.1f}%"
    )

    st.progress(int(diabetes_prob))

    with st.expander("입력 데이터 보기"):
        st.dataframe(input_data)