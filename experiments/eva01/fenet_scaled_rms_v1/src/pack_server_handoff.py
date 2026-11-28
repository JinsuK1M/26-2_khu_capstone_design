"""검증된 고정 입력의 보드 비트스트림/기준 특징을 새 전달 묶음에 보관한다. 표준 라이브러리만 사용."""
from pathlib import Path
import hashlib,json,gzip,tarfile,io,os,math,ast

PROJECT=Path.home()/'yolox_project'
ROOT=PROJECT/'experiments/eva01_fenet_scaled_rms_v1'
PREFIX=PROJECT/'experiments/eva01_board_k4_layout_v2'
FCM=PROJECT/'fcm_l37/fcm_bundle'
RUN='board_encode_20261129_015932_330399'
ARCHIVE_NAME='eva01_L100_20k_qp20_board_handoff_20261129_015932.tar.gz'


def digest(data):return hashlib.sha256(data).hexdigest()


def package():
    run=ROOT/'runs'/RUN
    report=json.loads((run/'report.json').read_text())
    if report.get('state')!='completed' or report.get('board_encode_execution_completed') is not True or report.get('codec_roundtrip_completed') is not True:
        raise RuntimeError('보드 연속 부호화/복호화 통과 기록이 없습니다.')
    if report.get('qp')!=20 or report['prefix_rknn_sha256']!='b6d833638fe9e99e54b1fa8dd5fa13cb611c8216ae50965c8e27b302e531ebb6' or report['fenet_rknn_sha256']!='942670e34c2ff78fa64c62d9f8c06d9a1a4250efcbb9caf3343ccb0544f54dac':
        raise RuntimeError('원하는20k/QP20 검증 결과가 아닙니다.')
    metadata=json.loads((run/'metadata.json').read_text())
    if any(metadata.get(key)!=value for key,value in {'C':256,'H':12,'W':12,'frame_height':192,'frame_width':192,'bitdepth':10,'qp':20}.items()):
        raise RuntimeError('잠재 특징/코덱 규격 불일치')
    if not math.isfinite(metadata['mean']) or not math.isfinite(metadata['std']) or metadata['std']<=0:raise RuntimeError('복원 통계 오류')
    contract=json.loads((PREFIX/'configs/contract.json').read_text())
    sources={
        'payload/stream.bin':run/'stream.bin',
        'payload/metadata.json':run/'metadata.json',
        'reference/k4_feature_npu.npy':run/'last_prefix_feature.npy',
        'reference/fenet_y_npu.npy':run/'last_fenet_y.npy',
        'reference/latent_after_hm.npy':run/'last_latent_after_hm.npy',
        'reference/k4_feature_cpu.npy':PREFIX/'inputs/reference_nchw.npy',
        'reference/input_normalized_nchw.npy':PREFIX/'inputs/input_nchw.npy',
        'reference/frame.jpg':PROJECT/'rknn_model_zoo/examples/yolox/model/bus.jpg',
        'codec/input10.yuv':run/'input10.yuv',
        'codec/decoded10.yuv':run/'decoded10.yuv',
        'codec/encoder_intra_main_rext.cfg':FCM/'hm/cfg/encoder_intra_main_rext.cfg',
        'code/fcm_common.py':FCM/'fcm_common.py',
        'records/board_encode_report.json':run/'report.json',
        'records/prefix_contract.json':PREFIX/'configs/contract.json',
        'records/fenet_numeric_report.json':ROOT/'runs/numeric_20261129_013417_649665/report.json',
        'records/fenet_original_spec.json':PROJECT/'experiments/eva01_fenet_L100_20k/bundle/spec.json',
    }
    data={}
    for name,path in sources.items():
        if not path.is_file() or path.stat().st_size==0:raise RuntimeError('필수 파일이 없거나 비었습니다: '+str(path))
        if path.stat().st_size>32*1024**2:raise RuntimeError('의도하지 않은 큰 파일입니다: '+str(path))
        data[name]=path.read_bytes()
    checks={'payload/stream.bin':report['bitstream_sha256'],'reference/k4_feature_cpu.npy':contract['reference_sha256'],'reference/input_normalized_nchw.npy':contract['input_sha256'],'reference/frame.jpg':contract['frame_sha256'],'code/fcm_common.py':report['quantizer_source_sha256'],'codec/encoder_intra_main_rext.cfg':report['hm_config_sha256']}
    for name,expected in checks.items():
        if digest(data[name])!=expected:raise RuntimeError('기준 해시 불일치: '+name)
    if len(data['payload/stream.bin'])!=metadata['bitstream_bytes']:raise RuntimeError('비트스트림 길이 불일치')
    for name in ('codec/input10.yuv','codec/decoded10.yuv'):
        if len(data[name])!=192*192*2:raise RuntimeError('10비트 단색16비트 저장 파일 크기 오류')
    # 원래 데이터 형상/저장 길이도 표준 라이브러리로 확인한다. pickle은 사용하지 않는다.
    shapes={'reference/k4_feature_npu.npy':(1,1408,22,22),
            'reference/k4_feature_cpu.npy':(1,1408,22,22),
            'reference/fenet_y_npu.npy':(1,256,12,12),
            'reference/latent_after_hm.npy':(1,256,12,12),
            'reference/input_normalized_nchw.npy':(1,3,352,352)}
    for name,shape in shapes.items():
        content=data[name]
        if content[:6]!=b'\x93NUMPY':raise RuntimeError('NPY 파일이 아닙니다: '+name)
        version=content[6:8]
        if version==b'\x01\x00':width=2;encoding='latin1'
        elif version in (b'\x02\x00',b'\x03\x00'):width=4;encoding='utf8' if version[0]==3 else 'latin1'
        else:raise RuntimeError('지원하지 않는 NPY 형식')
        length=int.from_bytes(content[8:8+width],'little');offset=8+width+length
        header=ast.literal_eval(content[8+width:offset].decode(encoding))
        if tuple(header['shape'])!=shape or header['descr']!='<f4' or header['fortran_order'] is not False:
            raise RuntimeError('NPY 형상/dtype/배치가 기대와 다릅니다: '+name)
        if len(content)-offset!=math.prod(shape)*4:raise RuntimeError('NPY 데이터 길이 불일치: '+name)
    readme='''EVA-01 L100 2만 장/QP20 보드 시험 입력 묶음

목적: 서버 담당자가 같은 입력/비트스트림으로 복호화·DRNet·검출 suffix 연결을 확인할 수 있도록 함.
서버 전송 프로토콜 또는 FCM 담당자의 EVA 구현과의 동일성이 확정된 묶음은 아님.

payload/stream.bin: 실제 보드 HM 비트스트림(10bit400/intra,192x192,QP20). 메타데이터/네트워크 헤더 제외.
payload/metadata.json: C=256,H=W=12,평균/표본표준편차(torch.std correction=1),QP,비트스트림 길이.
code/fcm_common.py: 이번 보드 시험에서 사용한 기존 YOLOX 양자화/타일링/통계 복원 코드 원본.
codec/decoded10.yuv: 검증된 HM 디코더 출력. little-endian uint16,192x192,값 범위0~1023.
reference/latent_after_hm.npy: 위 코드로 역타일링/통계 복원한 DRNet 전단 잠재 특징(1,256,12,12).
reference/fenet_y_npu.npy: 압축 전 보드 FENet 출력. 위 잠재 특징과 비교하면 양자화/코덱 손실을 볼 수 있음.
reference/k4_feature_npu.npy: 이번 FENet 입력으로 사용한 실제 보드 특징(1,1408,22,22). DRNet 복원 목표 비교용.
reference/k4_feature_cpu.npy: 같은 검증 사진의 CPU 기준 특징. 전체 경로 누적 차이 비교용.
reference/input_normalized_nchw.npy 및 frame.jpg: 같은 사진/입력 버퍼. 전처리 규칙은 records/prefix_contract.json 참고.
검증 입력은336x336 직접 리사이즈 후 정규화·오른쪽/아래16픽셀0패딩으로352x352를 만든 버퍼이다.
이는 시험 조건이며 팀 전체의 학습/최종 평가 전처리 합의를 대신하지 않는다.

서버에서 확인할 순서:
1 파일별 크기/SHA256을 manifest.json과 대조한다.
2 서버 HM 디코딩 결과를 codec/decoded10.yuv와 대조한다.
3 같은 역타일링/통계 복원 결과를 reference/latent_after_hm.npy와 대조한다.
4 현재 L100 2만 장 FENet과 짝인 DRNet 및 학습 때의 wrapper를 적용한다.
   DRNet 출력의 패딩 제거/특징 복원 규칙은 담당자 구현을 사용한다. 임의 crop/reshape로 대체하지 않는다.
5 검출 suffix에 들어갈 최종 특징(1,1408,22,22)을 얻은 뒤 blocks[4]부터 이어서 검출한다.
   패치 임베딩/위치 임베딩/앞4블록을 다시 적용하지 않는다.

이 묶음에는 DRNet/전체 검출기 가중치나 실행 가능한 서버가 없다. 기존 서버의 같은 체크포인트를 사용한다.
보드 출력 검증 및 압축/복호화 동작 완료 자료이며 DRNet 이후 정확도/mAP/E2E 측정 결과가 아니다.
기록의 API 시간/부호화 시간은 고정 입력1개 반복 값이다. 실제 연속 카메라/대역폭 실험이 아니다.
'''
    data['README.txt']=readme.encode()
    manifest={'version':'eva01_L100_20k_qp20_board_handoff_v1','source_board_run':RUN,'checkpoint_sha256':contract['checkpoint_sha256'],'split_k':4,'prefix_rknn_sha256':report['prefix_rknn_sha256'],'fenet_rknn_sha256':report['fenet_rknn_sha256'],'compatibility_with_teammate_eva_path':'not_yet_confirmed','files':{name:{'bytes':len(value),'sha256':digest(value)} for name,value in sorted(data.items())}}
    data['manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    out=ROOT/'transfers';out.mkdir(parents=True,exist_ok=True)
    target=out/ARCHIVE_NAME;temp=target.with_name(target.name+'.'+str(os.getpid())+'.part')
    try:
        with temp.open('wb') as stream:
            with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as gz:
                with tarfile.open(fileobj=gz,mode='w',format=tarfile.USTAR_FORMAT) as tf:
                    for name,value in sorted(data.items()):
                        item=tarfile.TarInfo(name);item.size=len(value);item.mode=0o644
                        tf.addfile(item,io.BytesIO(value))
            stream.flush();os.fsync(stream.fileno())
        archive_sha=digest(temp.read_bytes())
        if target.exists() and digest(target.read_bytes())!=archive_sha:raise RuntimeError('기존 전달 묶음과 다르므로 덮어쓰지 않습니다.')
        if target.exists():temp.unlink()
        else:temp.replace(target)
    finally:
        if temp.exists():temp.unlink()
    print('전달 자료 준비 완료. 모델/기존 결과는 변경하지 않았습니다.',flush=True)
    print('HANDOFF_ARCHIVE='+str(target),flush=True)
    print('HANDOFF_ARCHIVE_BYTES='+str(target.stat().st_size),flush=True)
    print('HANDOFF_ARCHIVE_SHA256='+archive_sha,flush=True)


if __name__=='__main__':package()
