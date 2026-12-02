"""EVA 서버 테스트 클라이언트 (보드 쪽 송신 코드의 참고 구현).

특징 .npy (1,1408,22,22)를 서버에 보내고 결과·왕복 시간을 출력한다. 모델·detectron2가 필요 없다.

예 (맥에서 서버를 켠 뒤 같은 맥에서):
  python eva_send_test.py --feat ~/eva/transfer_k4_v2/inputs/reference_nchw.npy --repeat 5
보드에서:
  python eva_send_test.py --host 100.90.83.29 --feat npu_output_nchw.npy --input-hw 336 336 --orig-hw 336 336
"""
import argparse
import json
import socket
import statistics
import struct
import time

import numpy as np


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("연결 끊김")
        buf += chunk
    return bytes(buf)


def send_msg(sock, data):
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock):
    (n,) = struct.unpack(">I", recv_exact(sock, 4))
    return recv_exact(sock, n)


class EvaLink:
    """보드에서 그대로 가져다 쓸 수 있는 송신기."""

    def __init__(self, host, port=9997, timeout=60):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def infer(self, feat_nchw, frame_id, input_hw, orig_hw, split_k=4, dtype="float32"):
        arr = np.ascontiguousarray(feat_nchw, dtype=np.dtype(dtype).newbyteorder("<"))
        hdr = {"mode": "eva_raw", "frame_id": frame_id, "split_k": split_k, "dtype": dtype,
               "shape": list(arr.shape), "input_hw": list(input_hw), "orig_hw": list(orig_hw)}
        t0 = time.perf_counter()
        send_msg(self.sock, json.dumps(hdr).encode())
        send_msg(self.sock, arr.tobytes())
        resp = json.loads(recv_msg(self.sock))
        resp["rtt_ms"] = (time.perf_counter() - t0) * 1000
        resp["net_ms"] = resp["rtt_ms"] - resp.get("server_ms", 0.0)
        resp["payload_bytes"] = arr.nbytes
        return resp

    def infer_fcm(self, bits, mean, std, frame_id, input_hw, orig_hw, split_k=4, qp=None):
        """FCM 압축 전송: payload = HM 비트스트림, 헤더에 mean·std (보드 metadata.json 값)."""
        hdr = {"mode": "eva_fcm", "frame_id": frame_id, "split_k": split_k, "latent_shape": [1, 256, 12, 12],
               "mean": float(mean), "std": float(std), "qp": qp, "input_hw": list(input_hw), "orig_hw": list(orig_hw)}
        t0 = time.perf_counter()
        send_msg(self.sock, json.dumps(hdr).encode())
        send_msg(self.sock, bytes(bits))
        resp = json.loads(recv_msg(self.sock))
        resp["rtt_ms"] = (time.perf_counter() - t0) * 1000
        resp["net_ms"] = resp["rtt_ms"] - resp.get("server_ms", 0.0)
        resp["payload_bytes"] = len(bits)
        return resp

    def close(self):
        self.sock.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9997)
    ap.add_argument("--feat", default=None, help="무압축: (1,1408,22,22) float32 .npy")
    ap.add_argument("--stream", default=None, help="FCM: HM 비트스트림 (stream.bin)")
    ap.add_argument("--meta", default=None, help="FCM: metadata.json (mean, std, qp)")
    ap.add_argument("--input-hw", type=int, nargs=2, default=[336, 336], help="패딩 전 리사이즈 크기")
    ap.add_argument("--orig-hw", type=int, nargs=2, default=None, help="원본 사진 크기 (박스 좌표계). 기본 = input-hw")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--save", default=None, help="마지막 응답을 JSON으로 저장")
    args = ap.parse_args()

    if bool(args.feat) == bool(args.stream):
        raise SystemExit("--feat(무압축) 또는 --stream + --meta(FCM) 중 하나만 주세요")
    if args.stream:
        bits = open(args.stream, "rb").read()
        meta = json.load(open(args.meta))
    else:
        feat = np.load(args.feat)
    link = EvaLink(args.host, args.port)
    rtts, servers = [], []
    for i in range(args.repeat):
        if args.stream:
            r = link.infer_fcm(bits, meta["mean"], meta["std"], i, args.input_hw, args.orig_hw or args.input_hw,
                               qp=meta.get("qp"))
        else:
            r = link.infer(feat, i, args.input_hw, args.orig_hw or args.input_hw, dtype=args.dtype)
        if r.get("error"):
            raise SystemExit(f"서버 오류: {r['error']}")
        rtts.append(r["rtt_ms"])
        servers.append(r["server_ms"])
        print(f"frame {i}: {len(r['dets'])}개 | {r['payload_bytes']/1024:.0f}KB | rtt {r['rtt_ms']:.0f} ms "
              f"(server {r['server_ms']:.0f} + net {r['net_ms']:.0f}) | t {r['t']}")
    link.close()
    print(f"\n중앙값: rtt {statistics.median(rtts):.0f} ms, server {statistics.median(servers):.0f} ms")
    print("마지막 결과 상위 10개:")
    for d in r["dets"][:10]:
        print(f"  {d['cls']:14s} {d['conf']:.4f}  {d['box']}")
    if args.save:
        json.dump(r, open(args.save, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
