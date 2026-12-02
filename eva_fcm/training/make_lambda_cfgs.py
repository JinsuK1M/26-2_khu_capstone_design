import re, shutil, sys, os
base = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
for tag, scale, epochs in (("M256_L10", 10, 22), ("M256_L100", 100, 22), ("M256_L100x66", 100, 66)):
    d = f"configs_eva_{tag}"; shutil.rmtree(d, ignore_errors=True); shutil.copytree("configs_eva_M256", d)
    p = f"{d}/single_layer/eva_k4.yaml"; s = open(p).read()
    lm = ", ".join(f"{i}: {v * scale:g}" for i, v in enumerate(base))
    s = re.sub(r"(?m)^  lmbda: .*$", f"  lmbda: {{{lm}}}", s)
    k = epochs / 22; ms = [round(m * k) for m in (10, 15, 18, 20)]
    s = re.sub(r"(?m)^  epochs: .*$", f"  epochs: {epochs}", s)
    s = re.sub(r"(?m)^  milestones: .*$", f"  milestones: {ms}", s)
    open(p, "w").write(s)
    print(tag, "| lmbda 최대", max(base) * scale, "| epochs", epochs, "| milestones", ms)
