with open('notebook.ipynb', 'rb') as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")
if len(lines) >= 77:
    line77 = lines[76]  # 0-indexed
    print(f"Line 77 length: {len(line77)} bytes")
    print(f"Line 77 repr: {repr(line77)}")
    if len(line77) >= 46:
        b = line77[45]  # 0-indexed for column 46
        print(f"Column 46 byte: {hex(b)} = {repr(chr(b))}")
    # Show all bytes
    for i, b in enumerate(line77):
        if b < 32 and b not in (0x0a, 0x0d, 0x09):
            print(f"  BAD CHAR at col {i+1}: {hex(b)}")
