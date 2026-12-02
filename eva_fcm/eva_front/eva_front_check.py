# eva_front_check.py : 진수님 input_nchw.npy → 앞 4블록 → reference_nchw.npy와 같은지 확인
import sys, numpy as np, torch
from eva_front_tools import load_front
w, inp, ref = sys.argv[1:4]
net = load_front(w); x = torch.from_numpy(np.load(inp)).float(); r = np.load(ref).astype(np.float64)
with torch.no_grad(): y = net(x)["last_feat"].numpy().astype(np.float64)
a, b = y.ravel(), r.ravel()
print("출력", y.shape, "| reference", r.shape)
print("cosine %.9f | 상대 L2 %.3e | 최대 |차이| %.3e | 평균 |차이| %.3e" % (a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), np.linalg.norm(a - b) / np.linalg.norm(b), np.abs(a - b).max(), np.abs(a - b).mean()))
