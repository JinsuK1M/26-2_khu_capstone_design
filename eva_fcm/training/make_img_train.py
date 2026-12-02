import re, sys
src_path = sys.argv[1] if len(sys.argv) > 1 else "train_first_stage.py"
out_path = sys.argv[2] if len(sys.argv) > 2 else "train_first_stage_img.py"
s = open(src_path).read()
INSERT = '''sys.path.insert(0, os.environ.get("EVA_FRONT_DIR", "/data/jin1625/eva_front"))
from eva_front_tools import EvaFrontModel
'''
old = 'task_model = build_vision_model(args.task, device, configs["vision_model"])'
assert s.count(old) == 1, f"바꿀 자리 불일치({s.count(old)}개): 원본이 예상과 달라서 만들지 않습니다"
s = s.replace(old, 'task_model = EvaFrontModel(os.environ.get("EVA_FRONT_W", "/data/jin1625/eva_front/front4.pth"), device)')
assert s.count("def parse_args(argv):") == 1
s = s.replace("def parse_args(argv):", INSERT + "\n\ndef parse_args(argv):")
open(out_path, "w").write(s)
import ast; ast.parse(s); print(f"생성 완료: {out_path} (문법 OK, 바뀐 자리 2곳)")
