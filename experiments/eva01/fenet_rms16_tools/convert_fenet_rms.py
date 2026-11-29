"""EVA FENet RMS의 FP16 제곱 중간값을 줄이는 별도 ONNX 변환 및 CPU 검증.

원본 모델과 입력 샘플은 수정하지 않는다. CPU 비교/범위 확인 후에만 새 모델을 저장한다.
RKNN 빌드/실제 NPU/DRNet/탐지/mAP 검증은 포함하지 않는다.
"""
from pathlib import Path
from datetime import datetime
import argparse,copy,gc,hashlib,json,math,os,tempfile
import numpy as np
import onnx
import onnxruntime as ort


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()


def save_json(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(path)


def options(level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL):
    opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
    opts.graph_optimization_level=level
    return opts


def session(path):return ort.InferenceSession(str(path),sess_options=options(),providers=['CPUExecutionProvider'])


def dims(v):return tuple(d.dim_value if d.HasField('dim_value') else None for d in v.type.tensor_type.shape.dim)


def check_contract(model):
    onnx.checker.check_model(model)
    if len(model.graph.input)!=1 or len(model.graph.output)!=1:raise RuntimeError('단일 입력/출력이 아닙니다.')
    x,y=model.graph.input[0],model.graph.output[0]
    if x.name!='features' or y.name!='y' or dims(x)!=(1,1408,22,22) or dims(y)!=(1,256,12,12):raise RuntimeError('EVA20k와 같은 고정 입출력 규격이 아닙니다.')
    if any(v.type.tensor_type.elem_type!=onnx.TensorProto.FLOAT for v in (x,y)):raise RuntimeError('입출력은 float32여야 합니다.')
    if any(v.data_location==onnx.TensorProto.EXTERNAL for v in model.graph.initializer):raise RuntimeError('외부 가중치 ONNX는 이 스크립트에서 지원하지 않습니다.')


def scalar_constants(model):
    result={v.name:onnx.numpy_helper.to_array(v) for v in model.graph.initializer}
    for n in model.graph.node:
        if n.op_type=='Constant':
            for a in n.attribute:
                if a.name=='value':result[n.output[0]]=onnx.numpy_helper.to_array(a.t)
                elif a.name=='value_float':result[n.output[0]]=np.array(a.f)
                elif a.name=='value_int':result[n.output[0]]=np.array(a.i)
    return result


def scale_rms(model,scale,expected_count):
    changed=copy.deepcopy(model)
    if any('rms_safe_' in v.name for v in changed.graph.initializer):raise RuntimeError('이미 RMS 배율 조정 흔적이 있습니다. 중복 적용하지 마세요.')
    before={v.name:v.SerializeToString() for v in changed.graph.initializer}
    values=scalar_constants(changed)
    powers=[n for n in changed.graph.node if n.op_type=='Pow' and '/norm/' in n.name]
    if len(powers)!=expected_count:raise RuntimeError('예상 RMS 개수와 다릅니다: '+str(len(powers)))
    mean_names=set();rows=[]
    for n in powers:
        value=values.get(n.input[1])
        if value is None or value.size!=1 or float(value.reshape(-1)[0])!=2:raise RuntimeError('정규화 제곱 연산이 아닙니다: '+n.name)
        consumers=[m for m in changed.graph.node if n.output[0] in m.input]
        if len(consumers)!=1 or consumers[0].op_type!='ReduceMean':raise RuntimeError('예상 Pow→ReduceMean 구조가 아닙니다: '+n.name)
        mean=consumers[0]
        if mean.name in mean_names:raise RuntimeError('중복 ReduceMean 연결')
        mean_names.add(mean.name)
        rows.append({'pow':n.name,'mean':mean.name,'pow_output':n.output[0],'restored_mean_output':mean.output[0]})
    changed.graph.initializer.extend([
        onnx.numpy_helper.from_array(np.array(scale,dtype=np.float32),name='rms_safe_export_scale'),
        onnx.numpy_helper.from_array(np.array(scale*scale,dtype=np.float32),name='rms_safe_export_scale_squared')])
    nodes=[]
    for n in changed.graph.node:
        if n.op_type=='Pow' and '/norm/' in n.name:
            old=n.input[0];scaled=old+'_rms_safe_export_div'
            nodes.append(onnx.helper.make_node('Div',[old,'rms_safe_export_scale'],[scaled],name=n.name+'_rms_safe_export_div'))
            n.input[0]=scaled;nodes.append(n)
        elif n.name in mean_names:
            old=n.output[0];scaled=old+'_rms_safe_export_mean'
            n.output[0]=scaled;nodes.append(n)
            nodes.append(onnx.helper.make_node('Mul',[scaled,'rms_safe_export_scale_squared'],[old],name=n.name+'_rms_safe_export_restore'))
        else:nodes.append(n)
    del changed.graph.node[:];changed.graph.node.extend(nodes)
    after={v.name:v.SerializeToString() for v in changed.graph.initializer}
    if any(after.get(name)!=value for name,value in before.items()):raise RuntimeError('RMS 변경 중 기존 initializer가 달라졌습니다.')
    check_contract(changed)
    return changed,rows


def errors(a,b):
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise RuntimeError('출력 형상/유한값 오류')
    a=a.astype(np.float64).ravel();b=b.astype(np.float64).ravel()
    return {'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),'max_abs':float(np.abs(a-b).max())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-model',required=True,type=Path)
    p.add_argument('--output-model',required=True,type=Path)
    p.add_argument('--samples-dir',required=True,type=Path,help='(1,1408,22,22) float32 input_*.npy. golden y가 아닌 FENet 입력 특징')
    p.add_argument('--sample-pattern',default='input_*.npy')
    p.add_argument('--fold-static',action='store_true',help='RMS 변경 전에 ORT BASIC으로 상수 접기. CPU 원본과 비교하며 initializer 표현은 달라질 수 있음')
    p.add_argument('--scale',type=float,default=16.)
    p.add_argument('--expected-rms',type=int,default=6)
    p.add_argument('--report',type=Path)
    args=p.parse_args()
    source=args.input_model.expanduser().absolute();output=args.output_model.expanduser().absolute()
    report_path=(args.report.expanduser().absolute() if args.report else output.with_name(output.name+'.validation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'))
    if source==output or output.exists():p.error('원본/기존 파일은 덮어쓰지 않습니다. 새 output-model 경로를 사용하세요.')
    if report_path in (source,output) or report_path.exists():p.error('report도 기존 모델/기록과 다른 새 경로여야 합니다.')
    scale=np.float32(args.scale)
    if not math.isfinite(float(scale)) or scale<=0 or not math.log2(float(scale)).is_integer() or not np.isfinite(np.float32(scale*scale)):p.error('scale은 제곱도 float32 유한값인 양의2의 거듭제곱이어야 합니다.')
    inputs=sorted(args.samples_dir.expanduser().glob(args.sample_pattern))
    if len(inputs)<3:p.error('서로 다른 입력 특징 파일을 최소3개 제공하세요.')
    if any(path.absolute() in (output,report_path) for path in inputs):p.error('샘플 파일은 출력 경로로 사용할 수 없습니다.')
    output.parent.mkdir(parents=True,exist_ok=True);report_path.parent.mkdir(parents=True,exist_ok=True)
    report={'state':'running','scope':'새 원본 ONNX 대비 RMS 변환의 CPU 수치·선택 중간값 범위 검사. RKNN/NPU/DRNet/최종 검출/mAP 검증 아님.','onnx':onnx.__version__,'onnxruntime':ort.__version__,'input_model':str(source),'output_model':str(output),'scale':float(scale),'fold_static_requested':args.fold_static,'formula':'mean((x/scale)^2)*scale^2 = mean(x^2); numerator/epsilon unchanged','samples':[]}
    def stage(text):report['stage']=text;save_json(report_path,report);print('[RMS 변환]',text,flush=True)
    try:
        stage('원본 고정 입출력/해시 확인')
        raw=onnx.load(str(source));check_contract(raw)
        report['input_sha256']=sha(source);report['input_initializer_count']=len(raw.graph.initializer)
        with tempfile.TemporaryDirectory(prefix='.rms_export_',dir=str(output.parent)) as temp:
            work=Path(temp);working=source
            if args.fold_static:
                stage('ORT BASIC 상수 접기 후보 생성')
                working=work/'folded.onnx';opts=options(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC);opts.optimized_model_filepath=str(working)
                fold_session=ort.InferenceSession(str(source),sess_options=opts,providers=['CPUExecutionProvider']);del fold_session;gc.collect()
            working_model=onnx.load(str(working));check_contract(working_model)
            stage('기존 working initializer를 유지하고 RMS 배율 조정')
            candidate,rows=scale_rms(working_model,scale,args.expected_rms)
            report['rms_changes']=rows;report['working_initializer_count']=len(working_model.graph.initializer)
            report['working_initializers_preserved_by_rms']=True
            report['initializer_note']='RMS 변경은 working initializer를 보존함. 선택한 상수 접기는 원본의 파라미터 표현/이름/형상을 바꿀 수 있으므로 전체 출력으로도 검증함.'
            staged=work/'candidate.onnx';onnx.save(candidate,str(staged))
            debug=copy.deepcopy(candidate)
            selected=[]
            for row in rows:selected.extend([row['pow_output'],row['restored_mean_output']])
            for name in selected:debug.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,None))
            old_session=session(source);new_session=session(staged)
            debug_session=ort.InferenceSession(debug.SerializeToString(),sess_options=options(),providers=['CPUExecutionProvider'])
            fingerprints=set()
            for i,path in enumerate(inputs):
                stage('CPU 입력 비교 '+str(i+1)+'/'+str(len(inputs)))
                x=np.load(path,allow_pickle=False)
                if x.shape!=(1,1408,22,22) or x.dtype!=np.float32 or not np.isfinite(x).all():raise RuntimeError('잘못된 입력 특징: '+str(path))
                sample_sha=sha(path)
                if sample_sha in fingerprints:raise RuntimeError('중복 내용의 입력 샘플입니다: '+str(path))
                fingerprints.add(sample_sha);x=np.ascontiguousarray(x)
                reference=old_session.run(['y'],{'features':x})[0];actual=new_session.run(['y'],{'features':x})[0]
                comparison=errors(actual,reference)
                middle=debug_session.run(selected,{'features':x})
                ranges=[]
                for name,value in zip(selected,middle):
                    finite=bool(np.isfinite(value).all());maximum=float(np.abs(value).max())
                    ranges.append({'name':name,'finite':finite,'max_abs':maximum,'within_fp16_finite_range':bool(finite and maximum<=float(np.finfo(np.float16).max))})
                row={'input_file':str(path),'input_sha256':sample_sha,'output_shape':list(actual.shape),'vs_new_original_onnx_cpu':comparison,'rms_ranges':ranges}
                report['samples'].append(row);save_json(report_path,report)
                if comparison['relative_l2']>1e-5:raise RuntimeError('원본/변환 CPU 출력 차이가 허용 기준을 넘습니다.')
                if not all(r['within_fp16_finite_range'] for r in ranges):raise RuntimeError('검사한 RMS 중간값이 FP16 유한 범위를 넘습니다. 범위/구조를 검토해야 합니다.')
            del old_session,new_session,debug_session;gc.collect()
            stage('검증 통과한 별도 ONNX 저장')
            if output.exists():raise RuntimeError('출력 경로가 검사 도중 생성돼 덮어쓰지 않고 중단합니다.')
            staged.replace(output)
        report.update(state='completed',output_sha256=sha(output),output_bytes=output.stat().st_size,scope_note='현재 입력 샘플의 CPU 검사만 통과. 새 가중치에서 실제 RKNN/NPU 재검증 및 대표 입력의 범위 검사를 해야 함.')
        return 0
    except BaseException as error:
        report.update(state='failed',error=repr(error));raise
    finally:
        save_json(report_path,report);print('검증 기록:',report_path,flush=True)
        print(json.dumps({'state':report['state'],'output_sha256':report.get('output_sha256'),'samples':len(report['samples'])},ensure_ascii=False),flush=True)


if __name__=='__main__':raise SystemExit(main())
