from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import pandas as pd

app = FastAPI(title="NeuralCD 认知诊断 API (多数据集版)")

BASE_DIR = Path(__file__).resolve().parent

# 配置 3 个数据集的文件名（把同学A给你的CSV改成这些名字）
DATASET_FILES = {
    "ASSIST2009": BASE_DIR / "mastery_assist2009.csv",
    "ASSIST2015": BASE_DIR / "mastery_assist2015.csv",
    "XES3G5M": BASE_DIR / "mastery_xes3g5m.csv",
}

# 启动时读取所有存在的数据集
DATAFRAMES = {}
for name, path in DATASET_FILES.items():
    if path.exists():
        df = pd.read_csv(path, encoding="utf-8-sig")
        df.set_index("student_id", inplace=True)
        DATAFRAMES[name] = df

if not DATAFRAMES:
    raise FileNotFoundError("未找到任何 mastery_*.csv 文件，请检查目录。")

class Req(BaseModel):
    dataset: str
    student_id: str

@app.get("/info")
def info(dataset: str = None):
    # 如果指定了数据集，返回该数据集的详情；否则返回可用数据集列表和默认数据集详情
    available = list(DATAFRAMES.keys())
    ds = dataset if dataset in DATAFRAMES else available[0]
    df = DATAFRAMES[ds]
    return {
        "available_datasets": available,
        "current_dataset": ds,
        "students": df.index.tolist(),
        "n_students": len(df),
        "skill_names": df.columns.tolist(),
        "n_skills": len(df.columns),
        "n_items": len(df.columns),
    }

@app.post("/predict")
def predict(req: Req):
    if req.dataset not in DATAFRAMES:
        return {"error": f"未知数据集 {req.dataset}"}
    df = DATAFRAMES[req.dataset]
    if req.student_id not in df.index:
        return {"error": f"未找到学生 {req.student_id}"}
    prob = float(df.loc[req.student_id].mean())
    return {
        "dataset": req.dataset,
        "student_id": req.student_id,
        "correct_probability": round(prob, 4),
    }

@app.post("/mastery")
def mastery(req: Req):
    if req.dataset not in DATAFRAMES:
        return {"error": f"未知数据集 {req.dataset}"}
    df = DATAFRAMES[req.dataset]
    if req.student_id not in df.index:
        return {"error": f"未找到学生 {req.student_id}"}
    row = df.loc[req.student_id]
    return {
        "dataset": req.dataset,
        "student_id": req.student_id,
        "skill_names": df.columns.tolist(),
        "mastery": [round(float(x), 4) for x in row.tolist()],
    }