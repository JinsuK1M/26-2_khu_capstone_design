"""정상 20k 번들을 검사하고, 검증된 전달 파일로 선택적으로 복구한다.

기존 번들과 파생 ONNX는 보관한다. 모든 파일이 맞아야 --run을 허용한다.
"""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_JSON = '{\n  "bundle_source": "FCM teammate supplied bundle_fenet_L100_20k folder and ZIP",\n  "reported_tar_gz_sha256": "b7190eb235d7ea3920228b7da7e6a01e54ff38c4addfa5ef856f4cf86f51821e",\n  "received_container": "ZIP, not the reported tar.gz",\n  "received_zip_sha256": "ad4af63fac4fc0250ab4436ab79e1f35705cfafa8000576dcaefe127e4bd2be9",\n  "received_zip_matches_extracted_files": true,\n  "files": {\n    "coco500_ids.txt": {\n      "sha256": "b104c25b842dd754cc5b669f737e195e86811f8f1bc7fd8f58ac33587f979706",\n      "bytes": 3404\n    },\n    "fenet_eva_k4.onnx": {\n      "sha256": "e8ac1c4f9efa2051f2202784abe16d5d2ccc4eadc9402562133f62ea1bfa11cd",\n      "bytes": 77975234\n    },\n    "samples/input_0.npy": {\n      "sha256": "646ef8a854df434a13c877352a4a0d41a139d4502e0f151a87c656b34317b431",\n      "bytes": 2726016\n    },\n    "samples/input_1.npy": {\n      "sha256": "5e16baaa404d0c2424252c931c1c0a865ef80f4c9d6d6f67c5c2dbdb67756e31",\n      "bytes": 2726016\n    },\n    "samples/input_2.npy": {\n      "sha256": "a2c0417caf7430ff96d9d9b3655daa50f58cf3dad48ff2faf46e7db4bfc05cc2",\n      "bytes": 2726016\n    },\n    "samples/output_torch_0.npy": {\n      "sha256": "3b4a5b5ea69ba24699cd52fa930337ec569230ea3daccd1432c840dd27881fca",\n      "bytes": 147584\n    },\n    "samples/output_torch_1.npy": {\n      "sha256": "0876946496edfe73c1db4c1d02be155f87e7523d2497388a408c2db138ed0f06",\n      "bytes": 147584\n    },\n    "samples/output_torch_2.npy": {\n      "sha256": "c5ee22b84d967bb0fabd6bd5644ec449b09bcc321e4cbb9a2b43ffef4bff5b8b",\n      "bytes": 147584\n    },\n    "spec.json": {\n      "sha256": "233e3d85678eea3186aec20f2dfd70146ebaeffafdfebb3ee04ecd11c1dd8d2b",\n      "bytes": 1471\n    },\n    "verify_onnx.py": {\n      "sha256": "ca4917ff9ca826f5135b722138083f3c069fb3af96b35c04519a234b43afecb5",\n      "bytes": 2486\n    }\n  },\n  "scope": "내부 모델·샘플 무결성 기록. 원래 tar.gz의 전체 해시는 원본 tar.gz 부재로 미확인."\n}\n'


RESTORE_ARCHIVE_SHA256 = "efa0c817f5f1ee15e4b11c625dcb4cb0aec8a88b4cf8096053432f0bdbb8b3c9"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda:stream.read(8*1024**2),b""):
            h.update(part)
    return h.hexdigest()


def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n")
    temp.replace(path)


def check_and_restore(root, expected_text=EXPECTED_JSON):
    expected=json.loads(expected_text)
    target=root/"configs/bundle_manifest.json"
    report=dict(state="running",scope="알려진20k 번들의 파일 무결성/설정 복구. RKNN 변환·실행·정확도 검증 아님.",checks=[])
    try:
        current=target.read_text()
        report["config_before_bytes"]=target.stat().st_size
        same=json.loads(current)==expected
        report["config_parse_status"]="valid"
    except (OSError,UnicodeError,json.JSONDecodeError) as error:
        same=False
        report["config_parse_status"]="invalid"
        report["config_error"]=repr(error)
    for name,meta in expected["files"].items():
        path=root/"bundle"/name
        row=dict(file=name,expected_bytes=meta["bytes"],expected_sha256=meta["sha256"])
        if not path.is_file():
            row["status"]="missing"
        else:
            row["actual_bytes"]=path.stat().st_size
            if row["actual_bytes"]!=meta["bytes"]:
                row["status"]="size_mismatch"
            else:
                row["actual_sha256"]=sha(path)
                row["status"]="ok" if row["actual_sha256"]==meta["sha256"] else "hash_mismatch"
        report["checks"].append(row)
        print("[파일 검사]",name,":",row["status"],flush=True)
    bad=[row for row in report["checks"] if row["status"]!="ok"]
    if bad:
        report.update(state="failed",bad_files=[row["file"] for row in bad],config_restored=False,
                      message="번들에 누락/불일치 파일이 있습니다. 모델/샘플을 변경하지 않았으며 RKNN 검사를 시작하지 않습니다.")
        return report
    backup=None
    if not same:
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            backup=target.with_name(target.name+".before_repair_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".bak")
            shutil.copy2(target,backup)
        write_json(target,expected)
    report.update(state="completed",config_restored=not same,backup_file=str(backup.relative_to(root)) if backup else None,
                  config_after_sha256=sha(target),
                  message="번들 전체 파일 무결성 확인 완료. 정상 manifest로 복구했거나 이미 정상입니다.")
    return report


def restore_bundle(root, archive_path, receipt, expected_text=EXPECTED_JSON,
                   expected_archive_sha256=RESTORE_ARCHIVE_SHA256):
    """임시 위치에서 전체 검증 후 교체한다. 기존 파일은 삭제하지 않는다."""
    expected = json.loads(expected_text)["files"]
    archive_path = Path(archive_path).resolve()
    receipt.update(state="checking_archive", archive=str(archive_path))
    actual_hash = sha(archive_path)
    receipt["archive_sha256"] = actual_hash
    if actual_hash != expected_archive_sha256:
        raise RuntimeError("전달 압축파일 해시가 다릅니다. 전송 완료 여부를 확인하세요.")
    needed = sum(meta["bytes"] for meta in expected.values()) + 64 * 1024**2
    available = shutil.disk_usage(root).free
    receipt.update(required_free_bytes=needed, available_bytes=available)
    if available < needed:
        raise RuntimeError("복구용 임시 파일을 만들 공간이 부족합니다.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    bundle = root / "bundle"
    backup = root / ("bundle_before_restore_" + stamp)
    fixed = root / "models/fenet_eva_k4_fixed.onnx"
    receipt["files_before"] = [
        dict(file=name, actual_bytes=(bundle/name).stat().st_size
             if (bundle/name).is_file() else None, expected_bytes=meta["bytes"])
        for name, meta in expected.items()
    ]
    with tempfile.TemporaryDirectory(prefix=".bundle_restore_", dir=root) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        receipt["state"] = "verifying_staged_files"
        with tarfile.open(archive_path, "r:gz") as archive:
            members = archive.getmembers()
            wanted = {"bundle/" + name for name in expected}
            if len(members) != len(wanted) or {m.name for m in members} != wanted:
                raise RuntimeError("압축파일의 파일 목록이 정상 번들과 다릅니다.")
            for member in members:
                if not member.isfile():
                    raise RuntimeError("일반 파일만 복구할 수 있습니다: " + member.name)
                name = member.name[len("bundle/"):]
                meta = expected[name]
                if member.size != meta["bytes"]:
                    raise RuntimeError("압축 내부 파일 크기 불일치: " + name)
                target = staged / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest, length=1024**2)
                if target.stat().st_size != meta["bytes"] or sha(target) != meta["sha256"]:
                    raise RuntimeError("복구 후보 파일 검증 실패: " + name)
        receipt["staged_verified_files"] = len(members)
        print("[복구] 압축파일 및 내부 10개 파일 검증 완료", flush=True)
        receipt["state"] = "installing_verified_bundle"
        # 이전 파생 모델도 보관하여 CPU 단계에서 정상 원본으로 다시 생성한다.
        if fixed.exists() or fixed.is_symlink():
            fixed_backup = fixed.with_name(fixed.name + ".before_restore_" + stamp + ".bak")
            fixed.rename(fixed_backup)
            receipt["derived_model_backup"] = str(fixed_backup.relative_to(root))
        if bundle.exists() or bundle.is_symlink():
            bundle.rename(backup)
            receipt["bundle_backup"] = str(backup.relative_to(root))
        try:
            staged.rename(bundle)
        except BaseException:
            if backup.exists() or backup.is_symlink():
                backup.rename(bundle)
            raise
    receipt["state"] = "completed"
    print("[복구] 정상 번들 설치 완료. 이전 번들은 보관했습니다.", flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true",help="모든 파일이 정상이면 FENet 검사를 이어 실행")
    parser.add_argument("--restore-archive",type=Path,help="해시가 고정된 정상 데이터 압축파일로 복구")
    args=parser.parse_args()
    folder=ROOT/"runs"/("bundle_repair_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    print("설정/번들 검사 시작. 기존 기록은 보존합니다.",flush=True)
    receipt = {}
    try:
        if args.restore_archive:
            restore_bundle(ROOT, args.restore_archive, receipt)
        report=check_and_restore(ROOT)
        if receipt:
            report["archive_restore"] = receipt
    except Exception as error:
        report=dict(state="failed",error=repr(error),archive_restore=receipt)
        write_json(folder/"report.json",report)
        print("복구/검사 중단:", error, flush=True)
        print("검사 기록:",folder/"report.json",flush=True)
        return 2
    write_json(folder/"report.json",report)
    print(report["message"],flush=True)
    print("검사 기록:",folder/"report.json",flush=True)
    if report["state"]!="completed":
        print("문제 파일:",", ".join(report["bad_files"]),flush=True)
        return 2
    if args.run:
        print("정상 파일 확인 완료. FENet 검사 실행기로 넘어갑니다.",flush=True)
        return subprocess.run(["bash","run_board.sh"],cwd=ROOT).returncode
    return 0


if __name__=="__main__":
    sys.exit(main())
