import streamlit as st
import requests

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="NeuralCD 认知诊断系统", layout="wide")
st.title("🎓 NeuralCD 学生认知诊断系统")
st.caption("选择学生ID，查看模型预测的答对概率及知识点掌握概率。")

@st.cache_data
def get_info():
    return requests.get(f"{API}/info", timeout=5).json()

try:
    info = get_info()
except Exception as e:
    st.error(f"无法连接API，请确认 api_server.py 已在终端中启动：{e}")
    st.stop()

students = info.get("students", [])
n_skills = info.get("n_skills", 1)
n_items = info.get("n_items", n_skills)

with st.sidebar:
    st.header("⚙️ 输入参数")
    student_id = st.selectbox("选择学生", students if students else ["S0"])
    item_id = st.number_input("题目ID（演示用）", min_value=1, max_value=n_items, value=1, step=1)
    btn = st.button("🔍 开始诊断", type="primary")

if btn:
    with st.spinner("模型推理中..."):
        r1 = requests.post(f"{API}/predict", json={"student_id": student_id})
        pred = r1.json()
        r2 = requests.post(f"{API}/mastery", json={"student_id": student_id})
        mas = r2.json()

    if "error" in pred:
        st.error(pred["error"])
    else:
        c1, c2 = st.columns(2)
        c1.metric("预测答对概率", f"{pred['correct_probability']:.2%}")
        c2.metric("当前学生ID", student_id)

        st.subheader("📊 知识点掌握概率（前30个）")
        skills = mas.get("skill_names", [])
        vals = mas.get("mastery", [])
        n_show = min(len(skills), 30)
        for k, v in zip(skills[:n_show], vals[:n_show]):
            st.write(k)
            st.progress(min(max(float(v), 0.0), 1.0), text=f"{float(v):.2%}")