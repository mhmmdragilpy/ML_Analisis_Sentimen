import subprocess

result = subprocess.run(['git', 'show', 'HEAD:notebook.ipynb'], capture_output=True)
raw = result.stdout
cr_count = raw.count(b'\r')
crlf_count = raw.count(b'\r\n')
print(f"Git blob size: {len(raw)} bytes")
print(f"CRLF count in git blob: {crlf_count}")
print(f"Standalone CR count: {cr_count - crlf_count}")

# Show bytes around position 2477
if len(raw) > 2500:
    for i in range(2470, 2490):
        b = raw[i]
        if 32 <= b < 127:
            label = chr(b)
        elif b == 0x0a:
            label = "LF"
        elif b == 0x0d:
            label = "CR"
        elif b == 0x09:
            label = "TAB"
        else:
            label = "CTRL"
        marker = " <<<" if i == 2477 else ""
        print(f"  pos {i}: {hex(b)} ({label}){marker}")
