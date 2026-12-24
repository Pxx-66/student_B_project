import streamlit as st
import requests

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="NeuralCD 实时认知诊断", layout="wide")
st.title("🎓 NeuralCD 实时学生认知诊断系统")
st.caption("后端已接入 PyTorch NeuralCD 模型，实时推理答对概率与知识点掌握度。")

# 获取后端信息
try:
    info_resp = requests.get(f"{API}/info", timeout=5)
    info_resp.raise_for_status()
    info = info_resp.json()
except Exception as e:
    st.error(f"无法获取后端信息，请确认 uvicorn 已启动在 {API}。错误：{e}")
    st.stop()

n_students = info["n_students"]
n_items = info["n_items"]

with st.sidebar:
    st.header("⚙️ 输入参数")
    student_id = st.number_input("学生ID（0 起始）", min_value=0, max_value=n_students - 1, value=0, step=1)
    item_id = st.number_input("题目ID（0 起始）", min_value=0, max_value=n_items - 1, value=0, step=1)
    btn = st.button("🔍 开始实时诊断", type="primary")

if btn:
    with st.spinner("PyTorch 模型推理中..."):
        try:
            r_pred = requests.post(
                f"{API}/predict",
                json={"student_id": int(student_id), "item_id": int(item_id)},
                timeout=10
            )
            r_pred.raise_for_status()
            pred = r_pred.json()

            r_mas = requests.post(
                f"{API}/mastery",
                json={"student_id": int(student_id)},
                timeout=10
            )
            r_mas.raise_for_status()
            mas = r_mas.json()
        except Exception as e:
            st.error(f"调用后端接口失败：{e}")
            st.text("predict 响应内容：" + (r_pred.text if 'r_pred' in locals() else "无"))
            st.text("mastery 响应内容：" + (r_mas.text if 'r_mas' in locals() else "无"))
            st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("预测答对概率", f"{pred['correct_probability']:.2%}")
    c2.metric("学生ID", student_id)
    c3.metric("题目ID", item_id)

    st.subheader("📊 知识点掌握概率（前30个）")
    skills = mas.get("skill_names", [])
    vals = mas.get("mastery", [])
    for k, v in zip(skills[:30], vals[:30]):
        st.write(k)
        st.progress(min(max(float(v), 0.0), 1.0), text=f"{float(v):.2%}")