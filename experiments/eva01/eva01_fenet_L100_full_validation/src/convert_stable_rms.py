"""Keep RMS mean scaled until sqrt; final87k has FP16-overflowing mean(x*x)."""
from pathlib import Path
import copy,json
import numpy as np
import onnx
import onnxruntime as ort
from convert_fenet_rms import check_contract,scalar_constants,options,errors
from shared import ROOT,BUNDLE,sha,save


def transform(source,scale=32.):
    m=copy.deepcopy(source);values=scalar_constants(m)
    if any('full_safe_' in v.name for v in m.graph.initializer):raise RuntimeError('이미 변환된 모델')
    before={v.name:v.SerializeToString() for v in m.graph.initializer}
    nodes=list(m.graph.node);rows=[];pre={};post={}
    powers=[n for n in nodes if n.op_type=='Pow' and '/norm/' in n.name]
    if len(powers)!=6:raise RuntimeError('예상 RMS6개와 다름')
    scale_name='full_safe_scale'
    m.graph.initializer.append(onnx.numpy_helper.from_array(np.array(scale,np.float32),scale_name))
    def only_consumer(output,kind):
        found=[n for n in nodes if output in n.input]
        if len(found)!=1 or found[0].op_type!=kind:raise RuntimeError('예상 연결 아님: '+output)
        return found[0]
    for index,power in enumerate(powers):
        exponent=values.get(power.input[1])
        if exponent is None or exponent.size!=1 or float(exponent.ravel()[0])!=2:raise RuntimeError('제곱 아님')
        mean=only_consumer(power.output[0],'ReduceMean')
        add=only_consumer(mean.output[0],'Add')
        sqrt=only_consumer(add.output[0],'Sqrt')
        reciprocal=only_consumer(sqrt.output[0],'Div')
        if reciprocal.input[1]!=sqrt.output[0]:raise RuntimeError('분모 연결 아님')
        if reciprocal.input[0]==power.input[0]:
            normal=reciprocal  # ORT BASIC folds x*(1/sqrt) into x/sqrt.
        else:
            if reciprocal.input[0] not in values or float(values[reciprocal.input[0]].ravel()[0])!=1:raise RuntimeError('역수 연결 아님')
            normal=only_consumer(reciprocal.output[0],'Mul')
            if power.input[0] not in normal.input:raise RuntimeError('원래 분자 연결 아님')
        epsilon_name=next(v for v in add.input if v!=mean.output[0]);epsilon=values.get(epsilon_name)
        if epsilon is None or epsilon.size!=1 or float(epsilon.ravel()[0])<=0:raise RuntimeError('epsilon 불명')
        new_eps=f'full_safe_epsilon_{index}'
        m.graph.initializer.append(onnx.numpy_helper.from_array(np.asarray(epsilon/np.float32(scale*scale),dtype=np.float32),new_eps))
        add.input[list(add.input).index(epsilon_name)]=new_eps
        old=power.input[0];scaled=old+f'_full_safe_div_{index}'
        pre[power.name]=onnx.helper.make_node('Div',[old,scale_name],[scaled],name=power.name+'_full_safe_div')
        power.input[0]=scaled
        old_sqrt=sqrt.output[0];scaled_sqrt=old_sqrt+'_full_safe_scaled'
        sqrt.output[0]=scaled_sqrt
        post[sqrt.name]=onnx.helper.make_node('Mul',[scaled_sqrt,scale_name],[old_sqrt],name=sqrt.name+'_full_safe_restore')
        rows.append({'power':power.name,'epsilon':float(epsilon.ravel()[0]),'scaled_epsilon':float(np.asarray(epsilon/np.float32(scale*scale)).ravel()[0]),
            'debug_outputs':[scaled,power.output[0],mean.output[0],add.output[0],scaled_sqrt,old_sqrt,reciprocal.output[0],normal.output[0]]})
    rewritten=[]
    for n in nodes:
        if n.name in pre:rewritten.append(pre[n.name])
        rewritten.append(n)
        if n.name in post:rewritten.append(post[n.name])
    del m.graph.node[:];m.graph.node.extend(rewritten)
    after={v.name:v.SerializeToString() for v in m.graph.initializer}
    assert all(after.get(k)==v for k,v in before.items())
    check_contract(m)
    return m,rows


def main():
    output=ROOT/'models/fenet_full_stable_rms32.onnx';record=ROOT/'results/stable_rms32_validation.json'
    if output.exists() or record.exists():raise RuntimeError('이미 산출물이 있음. 별도 실행 폴더 필요')
    report={'state':'running','scale':32.,'samples':[],
        'formula':'x / (32 * sqrt(mean((x/32)^2) + epsilon/1024)); numerator and trained weights unchanged',
        'reason':'Restoring mean(x^2) before sqrt overflows FP16 for final87k. Restore scale after sqrt instead.',
        'scope':'CPU equivalence and selected RMS intermediates for 3 supplied inputs only. Actual compiler/FP16/NPU must be rechecked.'}
    try:
        source=BUNDLE/'fenet_eva_k4.onnx';raw=onnx.load(source);check_contract(raw)
        report['input_sha256']=sha(source)
        folded=ROOT/'models/fenet_full_folded_working.onnx'
        opts=options(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC);opts.optimized_model_filepath=str(folded)
        foldsession=ort.InferenceSession(str(source),sess_options=opts,providers=['CPUExecutionProvider']);del foldsession
        working=onnx.load(folded);candidate,rows=transform(working)
        report['rms_changes']=rows;report['working_initializers_preserved']=True
        debug=copy.deepcopy(candidate);selected=[v for row in rows for v in row['debug_outputs']]
        for name in selected:debug.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,None))
        old=ort.InferenceSession(str(source),sess_options=options(),providers=['CPUExecutionProvider'])
        new=ort.InferenceSession(candidate.SerializeToString(),sess_options=options(),providers=['CPUExecutionProvider'])
        probe=ort.InferenceSession(debug.SerializeToString(),sess_options=options(),providers=['CPUExecutionProvider'])
        for i in range(3):
            x=np.load(BUNDLE/f'samples/input_{i}.npy',allow_pickle=False)
            ref=old.run(['y'],{'features':x})[0];y=new.run(['y'],{'features':x})[0]
            diff=errors(y,ref);middle=probe.run(selected,{'features':x})
            ranges=[{'name':n,'max_abs':float(np.abs(v).max()),'min_abs':float(np.abs(v).min()),'finite':bool(np.isfinite(v).all())} for n,v in zip(selected,middle)]
            assert diff['relative_l2']<=1e-5
            assert all(v['finite'] and v['max_abs']<=65504 for v in ranges)
            assert all(v['min_abs']>0 for v in ranges if v['name'] in {r['debug_outputs'][5] for r in rows})
            row={'sample':i,'vs_new_original_onnx_cpu':diff,'rms_ranges':ranges};report['samples'].append(row)
            print('[안정 RMS32]',i,'상대L2',diff['relative_l2'],'검사 중간값 최대',max(v['max_abs'] for v in ranges),flush=True)
        onnx.save(candidate,output)
        report.update(state='completed',output_sha256=sha(output),output_bytes=output.stat().st_size,
            fp16_note='Scaled epsilon is below FP16 subnormal minimum. Original epsilon 1e-8 is also below it. CPU equivalence is verified, but compiler fusion, underflow and unseen inputs require actual NPU validation. No clipping or learned parameter changes.')
    except BaseException as e:report.update(state='failed',error=repr(e));raise
    finally:save(record,report)


if __name__=='__main__':main()
