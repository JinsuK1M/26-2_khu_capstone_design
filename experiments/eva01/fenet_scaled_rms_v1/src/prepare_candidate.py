"""Mac에서만 실행: RMS 제곱 중간값을 줄이는 동치 ONNX 후보 및 CPU 검증 기록 생성."""
from pathlib import Path
import copy,hashlib,json
import numpy as np
import onnx
import onnxruntime as ort

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent/'eva01_fenet_L100_20k'
source=BASE/'models/fenet_eva_k4_fixed.onnx'
parent_sha='e8ac1c4f9efa2051f2202784abe16d5d2ccc4eadc9402562133f62ea1bfa11cd'
assert hashlib.sha256((BASE/'bundle/fenet_eva_k4.onnx').read_bytes()).hexdigest()==parent_sha
model=onnx.load(str(source)); initial={v.name:v.SerializeToString() for v in model.graph.initializer}
pow_nodes=[n for n in model.graph.node if n.op_type=='Pow' and '/norm/' in n.name]
assert len(pow_nodes)==6
factor=np.float32(16)
model.graph.initializer.extend([
    onnx.numpy_helper.from_array(np.array(factor,dtype=np.float32),name='rms_safe_scale_16'),
    onnx.numpy_helper.from_array(np.array(factor*factor,dtype=np.float32),name='rms_safe_scale_sq_256')])
means={}; changes=[]
for node in pow_nodes:
    consumers=[n for n in model.graph.node if node.output[0] in n.input]
    assert len(consumers)==1 and consumers[0].op_type=='ReduceMean'
    means[consumers[0].name]=consumers[0]
    changes.append({'pow':node.name,'mean':consumers[0].name,'scale':16.0,'formula':'mean((x/16)^2)*256 = mean(x^2); original numerator and epsilon unchanged'})
new=[]
for node in model.graph.node:
    if node.op_type=='Pow' and '/norm/' in node.name:
        old=node.input[0]; scaled=old+'_rms_safe_div16'
        new.append(onnx.helper.make_node('Div',[old,'rms_safe_scale_16'],[scaled],name=node.name+'_safe_div16'))
        node.input[0]=scaled;new.append(node)
    elif node.name in means:
        old=node.output[0]; scaled=old+'_rms_safe_mean'
        node.output[0]=scaled;new.append(node)
        new.append(onnx.helper.make_node('Mul',[scaled,'rms_safe_scale_sq_256'],[old],name=node.name+'_safe_restore256'))
    else:new.append(node)
del model.graph.node[:];model.graph.node.extend(new)
assert all(next(v for v in model.graph.initializer if v.name==name).SerializeToString()==data for name,data in initial.items())
onnx.checker.check_model(model)
output=ROOT/'models/fenet_scaled_rms.onnx';onnx.save(model,str(output))
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
base_session=ort.InferenceSession(str(source),sess_options=opts,providers=['CPUExecutionProvider'])
session=ort.InferenceSession(str(output),sess_options=opts,providers=['CPUExecutionProvider'])
debug=copy.deepcopy(model)
for n in debug.graph.node:
    if n.op_type=='Pow' and '/norm/' in n.name:
        debug.graph.output.append(onnx.helper.make_tensor_value_info(n.output[0],onnx.TensorProto.FLOAT,None))
debug_session=ort.InferenceSession(debug.SerializeToString(),sess_options=opts,providers=['CPUExecutionProvider'])
def metrics(a,b):
    a=a.astype('float64').ravel();b=b.astype('float64').ravel()
    return {'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),'max_abs':float(np.abs(a-b).max())}
rows=[]
for i in range(3):
    x=np.load(BASE/f'bundle/samples/input_{i}.npy',allow_pickle=False)
    torch=np.load(BASE/f'bundle/samples/output_torch_{i}.npy',allow_pickle=False)
    old=base_session.run(['y'],{'features':x})[0];new=session.run(['y'],{'features':x})[0]
    values=debug_session.run(None,{'features':x})[1:]
    row={'sample':i,'vs_torch':metrics(new,torch),'vs_original_fixed':metrics(new,old),'scaled_pow_abs_max':[float(np.abs(a).max()) for a in values]}
    assert row['vs_torch']['relative_l2']<1e-4 and row['vs_original_fixed']['relative_l2']<1e-5
    assert max(row['scaled_pow_abs_max'])<np.finfo(np.float16).max
    rows.append(row)
manifest={'version':'scaled_rms_v1','parent_original_onnx_sha256':parent_sha,'source_fixed_onnx_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'candidate_bytes':output.stat().st_size,'weights_unchanged':True,'original_initializer_count':len(initial),'added_scalar_constants':2,'changes':changes,'cpu_samples':rows,'scope':'Mac ORT CPU equivalence/range check only. RKNN, actual NPU, codec and detection/mAP not validated.'}
(ROOT/'configs/candidate.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
