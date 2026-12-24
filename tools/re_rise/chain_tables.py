"""Bounded table reads shared by the Rise and Wilds chain readers."""


def readable_count(size, header_end, offset, count, stride, label, diagnostics):
    if count == 0:
        return 0
    actual = min(count, (size - offset) // stride) if header_end <= offset < size else 0
    if actual != count:
        detail = {"table": label, "offset": offset, "stride": stride,
                  "declared": count, "read": actual}
        if detail not in diagnostics:
            diagnostics.append(detail)
    return actual


def incomplete_message(diagnostics):
    return "；".join(f"{d['table']} @ 0x{d['offset']:x}：声明 {d['declared']}，实读 {d['read']}"
                    for d in diagnostics)
