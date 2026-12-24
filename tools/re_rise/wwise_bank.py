# -*- coding: utf-8 -*-
"""Wwise BKHD bank 解析：按 DIDX 切出每个媒体，交给 vgmstream 转 wav。

Wilds 的 .sbnk 是标准 Wwise bank：
  BKHD  bank 头
  DIDX  媒体索引，每项 12 字节：id(u32) offset(u32) size(u32)，offset 相对 DATA 数据区
  DATA  媒体数据（Vorbis 等）
  HIRC  对象/事件定义
vgmstream 把整个 bank 当一个流，只会解出第一段，所以这里自己切。
"""
import os
import struct
import subprocess
import sys
import tempfile
import wave

CLI = os.environ.get("VGMSTREAM_CLI", "vgmstream-cli.exe")


class BankFormatError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def chunks(d):
    off = 0
    out = {}
    while off < len(d):
        if off + 8 > len(d):
            raise BankFormatError("truncated_chunk_header", f"偏移 {off} 处的 bank 块头不完整")
        magic = d[off:off + 4].decode("latin1")
        size = struct.unpack_from("<I", d, off + 4)[0]
        start = off + 8
        if size > len(d) - start:
            raise BankFormatError("truncated_chunk", f"{magic} 块声明 {size} 字节，实际剩余 {len(d) - start} 字节")
        if magic in ("DIDX", "DATA") and magic in out:
            raise BankFormatError("duplicate_chunk", f"bank 包含重复的 {magic} 块")
        out[magic] = (start, size)
        off = start + size
    return out


def media_index(d):
    ck = chunks(d)
    if "DIDX" not in ck or "DATA" not in ck:
        raise BankFormatError("missing_media_chunks", "不是标准 bank（缺 DIDX/DATA）")
    didx_off, didx_len = ck["DIDX"]
    data_off, data_len = ck["DATA"]
    if didx_len % 12:
        raise BankFormatError("invalid_didx_size", f"DIDX 块的 {didx_len} 字节不能组成完整的 12 字节记录")
    records = list(struct.iter_unpack("<III", memoryview(d)[didx_off:didx_off + didx_len]))
    seen = set()
    for mid, moff, msize in records:
        if mid in seen:
            raise BankFormatError("duplicate_media_id", f"DIDX 含重复媒体 ID {mid:08x}")
        if not msize or moff + msize > data_len:
            raise BankFormatError("invalid_media_range", f"媒体 {mid:08x} 的偏移 {moff}、长度 {msize} 对 DATA 无效")
        seen.add(mid)
    return data_off, records


def split_bank(path, out_dir):
    """Return validated media, or a BankFormatError before writing any WEM."""
    with open(path, "rb") as source:
        d = source.read()
    try:
        data_off, records = media_index(d)
    except BankFormatError as err:
        return [], err
    os.makedirs(out_dir, exist_ok=True)
    media = []
    for i, (mid, moff, msize) in enumerate(records):
        raw = d[data_off + moff: data_off + moff + msize]
        p = os.path.join(out_dir, "%08x.wem" % mid)
        with open(p, "wb") as f:
            written = f.write(raw)
        media.append({"id": mid, "path": p, "bytes": written, "index": i})
    return media, None


def to_wav(src, dst):
    """Validate a fresh decoder output before replacing an existing WAV."""
    try:
        with tempfile.TemporaryDirectory(prefix="wwise-wav-", dir=os.path.dirname(os.path.abspath(dst))) as work:
            candidate = os.path.join(work, "decoded.wav")
            proc = subprocess.run([CLI, "-o", candidate, src], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=120)
            if proc.returncode:
                log = (proc.stderr or proc.stdout or "").strip()[-200:]
                return None, f"vgmstream 退出码 {proc.returncode}" + (f"，{log}" if log else "")
            if not os.path.isfile(candidate):
                return None, "vgmstream 退出 0 但未生成 WAV"
            with wave.open(candidate, "rb") as audio:
                frames = audio.getnframes()
                if not frames:
                    return None, "WAV 没有音频帧"
                audio.setpos(frames - 1)
                if len(audio.readframes(1)) != audio.getnchannels() * audio.getsampwidth():
                    return None, "WAV 音频数据截断"
                info = {"rate": str(audio.getframerate()), "samples": str(frames)}
            for line in (proc.stdout or "").splitlines():
                if "encoding:" in line:
                    info["encoding"] = line.split(":", 1)[1].strip()
            os.replace(candidate, dst)
            return info, None
    except subprocess.TimeoutExpired as exc:
        log = exc.stderr or exc.stdout or ""
        if isinstance(log, bytes):
            log = log.decode("utf-8", "replace")
        excerpt = log.strip()[-200:]
        return None, f"vgmstream 转码超时（{exc.timeout} 秒）" + (f"，{excerpt}" if excerpt else "")
    except (wave.Error, EOFError) as exc:
        return None, f"WAV 格式无效{f'，{exc}' if str(exc) else ''}"
    except OSError as exc:
        return None, str(exc)


def main():
    bank = sys.argv[1]
    out_dir = sys.argv[2]
    media, err = split_bank(bank, out_dir)
    if err:
        print(f"失败 [{err.code}]: {err}", file=sys.stderr)
        return 1
    print("媒体数:", len(media))
    ok = 0
    total_bytes = 0
    for m in media:
        wav = os.path.splitext(m["path"])[0] + ".wav"
        info, e = to_wav(m["path"], wav)
        if info:
            ok += 1
            total_bytes += os.path.getsize(wav)
            if ok <= 6:
                print("  [%3d] id=%08x %6d B  %s  %s" % (
                    m["index"], m["id"], m["bytes"],
                    info.get("rate", ""), info.get("samples", "")))
        elif ok < 6:
            print("  [%3d] id=%08x 转码失败: %s" % (m["index"], m["id"], e))
    print("成功转码: %d / %d，wav 总计 %.1f MB" % (ok, len(media), total_bytes / 1048576))


if __name__ == "__main__":
    sys.exit(main())
