#!/usr/bin/env python3
"""RE sanity probe: identify a bitwise CRC-32 from x86-64 asm. Usage: rtest.py URL MAX_TOKENS OUTFILE"""
import json, sys, time, urllib.request

url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
out = sys.argv[3] if len(sys.argv) > 3 else None

ASM = """f:
    mov     eax, -1
    test    rsi, rsi
    je      .L4
    add     rsi, rdi
.L3:
    movzx   edx, BYTE PTR [rdi]
    add     rdi, 1
    xor     eax, edx
    mov     ecx, 8
.L2:
    mov     edx, eax
    shr     eax
    and     edx, 1
    neg     edx
    and     edx, -306674912
    xor     eax, edx
    sub     ecx, 1
    jne     .L2
    cmp     rdi, rsi
    jne     .L3
.L4:
    not     eax
    ret
"""
prompt = ("Reverse engineer this x86-64 (System V) function. 1) Give equivalent C. "
          "2) Identify the exact algorithm and the constant in hex. "
          '3) What does f("123456789", 9) return? Be concise.\n\n' + ASM)
body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                   "max_tokens": max_tokens, "temperature": 0.6}).encode()
req = urllib.request.Request(url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=7200))
dt = time.time() - t0
msg = r["choices"][0]["message"]
content = msg.get("content") or ""
reasoning = msg.get("reasoning_content") or ""
tim = r.get("timings", {})
print(f"elapsed_s={dt:.1f} completion_tokens={r['usage']['completion_tokens']} "
      f"predicted_per_s={tim.get('predicted_per_second')} reasoning_chars={len(reasoning)} "
      f"finish={r['choices'][0]['finish_reason']}")
ok = all(s in (content + reasoning[-3000:]).upper() for s in ("EDB88320", "CBF43926"))
print("CHECK", "PASS" if ok and content else "FAIL")
print(content if content else "[no final answer] tail: " + reasoning[-1200:])
if out:
    open(out, "w").write(json.dumps(r, indent=1))
