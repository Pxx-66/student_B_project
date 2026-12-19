from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import pandas as pd

app = FastAPI(title="NeuralCD 认知诊断 API (CSV演示版)")

# 自动定位同目录下的 csv 文件
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "mastery_neuralcd.csv"

if not CSV_PATH.exists():
    raise FileNotFoundError(f"找不到文件：{CSV_PATH}")

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
df.set_index("student_id", inplace=True)

class StudentReq(BaseModel):
    student_id: str

@app.get("/info")
def info():
    students = df.index.tolist()
    skill_names = df.columns.tolist()
    return {
        "students": students,
        "n_students": len(students),
        "skill_names": skill_names,
        "n_skills": len(skill_names),
        "n_items": len(skill_names)  # 补齐 n_items，防止网页报 KeyError
    }

@app.post("/mastery")
def mastery(req: StudentReq):
    if req.student_id not in df.index:
        return {"error": f"未找到学生 {req.student_id}"}
    row = df.loc[req.student_id]
    return {
        "student_id": req.student_id,
        "skill_names": df.columns.tolist(),
        "mastery": [round(float(x), 4) for x in row.tolist()]
    }

@app.post("/predict")
def predict(req: StudentReq):
    if req.student_id not in df.index:
        return {"error": f"未找到学生 {req.student_id}"}
    row = df.loc[req.student_id]
    # 演示版用该学生的平均掌握度作为预测答对概率
    prob = float(row.mean())
    return {
        "student_id": req.student_id,
        "correct_probability": round(prob, 4)
    }