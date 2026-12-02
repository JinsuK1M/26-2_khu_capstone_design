import re, shutil, yaml
base = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
for tag, scale in (("L100", 100), ("L300", 300), ("L1000", 1000)):
    d = f"configs_eva_img_{tag}"; shutil.rmtree(d, ignore_errors=True); shutil.copytree("configs_eva_M256", d)
    p = f"{d}/single_layer/eva_k4.yaml"; s = open(p).read()
    m = re.search(r"(?ms)^dataset:\n(.*?)(?=^\S)", s); assert m, "dataset 블록을 못 찾았습니다"
    blk = re.sub(r"(?m)^  type: .*$", "  type: OpenImageEVALMDB", m.group(1))
    blk = re.sub(r"(?m)^  validation_type: .*$", "  validation_type: ValidationEVALMDB", blk)
    s = s[: m.start(1)] + blk + s[m.end(1):]
    lm = ", ".join(f"{i}: {v * scale:g}" for i, v in enumerate(base))
    s = re.sub(r"(?m)^  lmbda: .*$", f"  lmbda: {{{lm}}}", s)
    open(p, "w").write(s); y = yaml.safe_load(s)
    assert y["dataset"]["type"] == "OpenImageEVALMDB" and y["dataset"]["validation_type"] == "ValidationEVALMDB"
    assert y["loss_parameters"]["type"] == "SobelEdgeWeightedRateDistortionLoss", "손실 종류가 바뀌었습니다"
    print(tag, "| dataset", y["dataset"]["type"], "| loss", y["loss_parameters"]["type"], "| lmbda 최대", max(y["loss_parameters"]["lmbda"].values()),
          "| epochs", y["training"]["epochs"], y["training"]["milestones"], "| M", y["fedrnet"]["M"])
