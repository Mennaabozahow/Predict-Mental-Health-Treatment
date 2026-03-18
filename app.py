import streamlit as st
import joblib
import pandas as pd
import numpy as np

try:
    model = joblib.load('Decision_Tree.jbl')
    scaler = joblib.load('scaler.jbl')
except:
    st.error("خطأ: تأكد من وجود ملفات الموديل (Decision_Tree.jbl و scaler.jbl) في نفس المجلد.")

st.set_page_config(page_title="MindCare System", page_icon="🧠", layout="centered")

st.markdown("""
    <style>
    .main { direction: rtl; text-align: right; }
    div.stButton > button:first-child { 
        background-color: #0984e3; 
        color: white; 
        width: 100%; 
        font-size: 20px;
        font-weight: bold;
    }
    label { font-size: 16px !important; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

st.title("🧠 نظام MindCare لتحليل الصحة النفسية")
st.write("أجب عن الأسئلة التالية للحصول على تقييم دقيق بناءً على نموذج الذكاء الاصطناعي.")
st.markdown("---")

countries = {"United Kingdom": 0, "United States": 1, "Canada": 2, "Other": 3}
occupations = {"Corporate": 0, "Student": 1, "Business": 2, "Housewife": 3, "Others": 4}
scale_mapping = {"لا (No)": 0, "ربما (Maybe/Sometimes)": 2, "نعم (Yes)": 3}

col1, col2 = st.columns(2)

with col1:
    country_name = st.selectbox("دولة الإقامة", list(countries.keys()))
    occ_name = st.selectbox("الوظيفة الحالية", list(occupations.keys()))
    fam_history = st.selectbox("هل يوجد تاريخ مرضي بالعائلة؟", ["لا (No)", "نعم (Yes)"])
    habits = st.selectbox("هل لاحظت تغير في عاداتك اليومية؟", list(scale_mapping.keys()))
    mental_hist = st.selectbox("هل عانيت من مشاكل نفسية سابقاً؟", list(scale_mapping.keys()))

with col2:
    stress_inc = st.selectbox("هل تشعر بزيادة في مستوى التوتر؟", list(scale_mapping.keys()))
    mood = st.selectbox("هل تعاني من تقلبات مزاجية؟", list(scale_mapping.keys()))
    coping = st.selectbox("هل تجد صعوبة في التأقلم مع المشكلات؟", list(scale_mapping.keys()))
    work_int = st.selectbox("هل فقدت الاهتمام بالعمل مؤخراً؟", list(scale_mapping.keys()))
    
    s_val = scale_mapping[stress_inc]
    c_val = scale_mapping[coping]
    stress_score = s_val + c_val

if st.button("تحليل الحالة الآن"):
    user_input = np.array([[
        countries[country_name],
        occupations[occ_name],
        3 if fam_history == "نعم (Yes)" else 0,
        scale_mapping[habits],
        scale_mapping[mental_hist],
        scale_mapping[stress_inc],
        scale_mapping[mood],
        scale_mapping[coping],
        scale_mapping[work_int],
        stress_score
    ]])

    user_scaled = scaler.transform(user_input)
    
    # التوقع
    prediction = model.predict(user_scaled)

    st.markdown("---")
    if prediction[0] == 1:
        st.error("### النتيجة: المؤشرات تشير إلى احتمالية احتياجك لدعم نفسي.")
        st.info("ننصحك بزيارة مختص للاطمئنان على صحتك النفسية.")
    else:
        st.success("### النتيجة: حالتك النفسية تبدو مستقرة حالياً.")
        st.write("استمر في الحفاظ على توازنك وروتينك الصحي.")