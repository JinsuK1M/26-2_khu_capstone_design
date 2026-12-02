import glob, importlib, importlib.util, os, shutil, sys, traceback
BASE = "/data/jin1625/eva_det/det"; STUB = "/data/jin1625/eva_det/stubs"; CKPT = "/data/jin1625/eva_front/eva_coco_det.pth"
LST = "/data/jin1625/eva_det/auto_stubs.txt"
def stage(m): print(f"\n=== {m}", flush=True)
def w(p, t): os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(t)
GENERIC = '''class _D:
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return _D()
    def __getattr__(self, n): return _D()
    def __iter__(self): return iter(())
def __getattr__(name):
    if name.startswith("__"): raise AttributeError(name)
    return _D()
'''
TIMM = '''import torch, torch.nn as nn, collections.abc, itertools
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str): return tuple(x)
        return tuple(itertools.repeat(x, n))
    return parse
to_1tuple, to_2tuple, to_3tuple, to_4tuple = _ntuple(1), _ntuple(2), _ntuple(3), _ntuple(4)
def to_ntuple(n): return _ntuple(n)
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0, scale_by_keep=True):
        super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training: return x
        keep = 1 - self.drop_prob; m = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep); return x * m / keep
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0, **kw):
        super().__init__(); out_features = out_features or in_features; hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features); self.act = act_layer(); self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features); self.drop2 = nn.Dropout(drop)
    def forward(self, x): return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))
def trunc_normal_(t, mean=0.0, std=1.0, a=-2.0, b=2.0): return nn.init.trunc_normal_(t, mean=mean, std=std, a=a * std, b=b * std)
lecun_normal_ = trunc_normal_
'''
def stub(name, text=GENERIC):
    parts = name.split(".")
    for i in range(1, len(parts)):
        init = os.path.join(STUB, *parts[:i], "__init__.py")
        if not os.path.exists(init): w(init, GENERIC)
    w(os.path.join(STUB, *parts, "__init__.py"), text)
try:
    stage("1) 스텁 만들기 (fairscale, timm 은 기능 포함, 나머지는 자동)")
    stub("fairscale"); stub("fairscale.nn"); stub("fairscale.nn.checkpoint", "def checkpoint_wrapper(m, *a, **k):\n    return m\n")
    stub("timm"); stub("timm.models"); stub("timm.models.layers", TIMM)
    auto = [l.strip() for l in open(LST)] if os.path.exists(LST) else []
    for m in auto: stub(m)
    print("자동으로 만든 스텁:", auto if auto else "(아직 없음)")
    stage("2) 설치된 detectron2의 컴파일 파일(_C)을 포크 폴더로 복사")
    orig = os.path.dirname(importlib.util.find_spec("detectron2").origin); so = glob.glob(f"{orig}/_C*.so")
    for f in so: shutil.copy(f, f"{BASE}/detectron2/")
    print("복사한 파일:", [os.path.basename(x) for x in so])
    sys.path.insert(0, STUB); sys.path.insert(0, BASE)
    import detectron2; print("사용 중인 detectron2:", detectron2.__file__)
    from detectron2.config import LazyConfig, instantiate
    stage("3) 설정 읽고 모델 만들기")
    import torch
    cfg = LazyConfig.load(f"{BASE}/projects/ViTDet/configs/COCO/cascade_mask_rcnn_vitdet_eva.py")
    cfg.model.backbone.net.use_act_checkpoint = False
    model = instantiate(cfg.model)
    print("모델 파라미터 %.0fM | 종류 %s" % (sum(p.numel() for p in model.parameters()) / 1e6, type(model).__name__))
    stage("4) 가중치 로딩 (키 비교)")
    ck = torch.load(CKPT, map_location="cpu"); ck = ck.get("model", ck)
    ms, cs = set(model.state_dict()), set(ck)
    print("모델 키", len(ms), "| 체크포인트 키", len(cs), "| 모델에만", len(ms - cs), sorted(ms - cs)[:4], "| 체크포인트에만", len(cs - ms), sorted(cs - ms)[:4])
    res = model.load_state_dict(ck, strict=False); print("load_state_dict 완료 (missing %d, unexpected %d)" % (len(res.missing_keys), len(res.unexpected_keys)))
    del ck
    stage("5) GPU에서 실제 이미지 한 장으로 끝까지 돌려 보기")
    import cv2, lmdb, numpy as np
    env = lmdb.open("/data/jin1625/fctm-training/data/fcm_traindata_fe1/validation.lmdb", readonly=True, lock=False)
    with env.begin() as txn: _, val = next(iter(txn.cursor()))
    bgr = cv2.imdecode(np.frombuffer(val, np.uint8), cv2.IMREAD_COLOR); h0, w0 = bgr.shape[:2]
    sc = 1024.0 / max(h0, w0); img = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (int(w0 * sc), int(h0 * sc)))
    t = torch.from_numpy(img.transpose(2, 0, 1).copy()).float().cuda()
    model = model.eval().cuda()
    with torch.no_grad(): out = model([{"image": t, "height": h0, "width": w0}])
    ins = out[0]["instances"]; print("원본 이미지", (h0, w0), "| 검출", len(ins), "개 | 점수>0.5:", int((ins.scores > 0.5).sum()))
    print("상위 5개 (클래스 id, 점수):", [(int(c), round(float(s), 2)) for c, s in zip(ins.pred_classes[:5], ins.scores[:5])])
    print("\n모든 단계 통과")
except ModuleNotFoundError as e:
    name = e.name; tries = int(os.environ.get("PROBE_TRY", "0"))
    if name and name.split(".")[0] not in ("detectron2", "projects", "configs") and tries < 12:
        known = [l.strip() for l in open(LST)] if os.path.exists(LST) else []
        if name not in known:
            open(LST, "a").write(name + "\n"); os.environ["PROBE_TRY"] = str(tries + 1)
            print(f"\n[자동] 없는 패키지 '{name}' 를 스텁으로 대체하고 처음부터 다시 시작합니다 ({tries + 1}/12)", flush=True)
            os.execv(sys.executable, [sys.executable] + sys.argv)
    print("\n실패:", repr(e)); print("".join(traceback.format_exc().splitlines(True)[-10:])); sys.exit(1)
except Exception as e:
    print("\n실패:", repr(e)[:400]); print("".join(traceback.format_exc().splitlines(True)[-10:])); sys.exit(1)
