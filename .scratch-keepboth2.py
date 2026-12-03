import sys, re
# keep-both resolver: U-empty -> B; B-empty -> U; else U then B
for path in sys.argv[1:]:
    lines = open(path, encoding='utf-8', errors='surrogateescape').read().split('\n')
    out = []
    i = 0
    n = 0
    while i < len(lines):
        L = lines[i]
        if L.startswith('<<<<<<<'):
            u0 = i + 1
            m = next(j for j in range(u0, len(lines)) if lines[j].startswith('======='))
            b0 = m + 1
            e = next(j for j in range(b0, len(lines)) if lines[j].startswith('>>>>>>>'))
            U = lines[u0:m]; B = lines[b0:e]
            if not [x for x in U if x.strip()]:
                out.extend(B)
            elif not [x for x in B if x.strip()]:
                out.extend(U)
            else:
                out.extend(U)
                if U and B and not U[-1].strip().endswith((';', '{', '}', ',', ':', ')')) and not U[-1].strip().startswith('//'):
                    out.append('')
                out.extend(B)
            i = e + 1
            n += 1
        else:
            out.append(L)
            i += 1
    open(path, 'w', encoding='utf-8', errors='surrogateescape', newline='').write('\n'.join(out))
    print(f"{path}: resolved {n}")
