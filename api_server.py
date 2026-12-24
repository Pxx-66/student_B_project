from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import torch
from data_loader import load_dataset
from neuralcd_model import NeuralCD
from fastapi.encoders import jsonable_encoder

app = FastAPI(title="NeuralCD 实时推理 API")

BASE_DIR = Path(__file__).resolve().parent
DATASET_NAME = "assist2009"   # 如果你用的是 xes3g5m，改成 "xes3g5m"
MODEL_PATH = BASE_DIR / "neuralcd_best.pth"

# 加载数据集元信息（构建 Q 矩阵、获取 n_students/n_items/n_skills）
bundle = load_dataset(BASE_DIR, DATASET_NAME)

# 初始化并加载 PyTorch 模型
model = NeuralCD(
    n_students=bundle.n_students,
    n_items=bundle.n_items,
    n_skills=bundle.n_skills,
    Q=bundle.Q,
    hidden=64,
)
state_dict = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
model.load_state_dict(state_dict)
model.eval()

class PredictReq(BaseModel):
    student_id: int
    item_id: int

class StudentReq(BaseModel):
    student_id: int

@app.get("/info")
def info():
    return {
        "dataset": DATASET_NAME,
        "n_students": bundle.n_students,
        "n_items": bundle.n_items,
        "n_skills": bundle.n_skills,
        "skill_names": bundle.skill_names,
    }

@app.post("/predict")
def predict(req: PredictReq):
    s = torch.tensor([req.student_id], dtype=torch.long)
    i = torch.tensor([req.item_id], dtype=torch.long)
    with torch.no_grad():
        prob = model(s, i).item()
    return {
        "student_id": req.student_id,
        "item_id": req.item_id,
        "correct_probability": round(float(prob), 4),
    }

@app.post("/mastery")
def mastery(req: StudentReq):
    s = torch.tensor([req.student_id], dtype=torch.long)
    with torch.no_grad():
        m = model.mastery(s)[0]

    mastery_list = [float(x) for x in m.tolist()]

    return {
        "student_id": req.student_id,
        "skill_names": bundle.skill_names,
        "mastery": mastery_list,
    }