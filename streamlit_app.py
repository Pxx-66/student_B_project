import streamlit as st
import requests

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="NeuralCD 认知诊断系统", layout="wide")
st.title("🎓 NeuralCD 学生认知诊断系统（多数据集）")

@st.cache_data
def get_info(dataset=None):
    url = f"{API}/info" + (f"?dataset={dataset}" if dataset else "")
    return requests.get(url, timeout=5).json()

try:
    first_info = get_info()
except Exception as e:
    st.error(f"无法连接API：{e}")
    st.stop()

available_datasets = first_info.get("available_datasets", ["ASSIST2009"])

with st.sidebar:
    st.header("⚙️ 参数设置")
    ds = st.selectbox("选择数据集", available_datasets)
    info = get_info(ds)
    students = info.get("students", [])
    n_skills = info.get("n_skills", 1)
    
    student_id = st.selectbox("选择学生", students[:200] if students else ["S0"])
    item_id = st.number_input("题目ID（演示用）", min_value=1, max_value=n_skills, value=1, step=1)
    btn = st.button("🔍 开始诊断", type="primary")

if btn:
    with st.spinner("模型推理中..."):
        payload = {"dataset": ds, "student_id": student_id}
        pred = requests.post(f"{API}/predict", json=payload).json()
        mas = requests.post(f"{API}/mastery", json=payload).json()

    if "error" in pred:
        st.error(pred["error"])
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("当前数据集", ds)
        c2.metric("预测答对概率", f"{pred['correct_probability']:.2%}")
        c3.metric("学生ID", student_id)

        st.subheader("📊 知识点掌握概率（前30个）")
        skills = mas.get("skill_names", [])
        vals = mas.get("mastery", [])
        for k, v in zip(skills[:30], vals[:30]):
            st.write(k)
            st.progress(min(max(float(v), 0.0), 1.0), text=f"{float(v):.2%}")