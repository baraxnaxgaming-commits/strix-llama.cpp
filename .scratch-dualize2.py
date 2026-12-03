import subprocess, re
path = r"src/llama-graph.cpp"
t = open(path, encoding='utf-8', errors='surrogateescape').read()
lines = t.split('\n')

def ref_text(ref, sig_pat, inp_type):
    src = subprocess.run(["git","show",f"{ref}:src/llama-graph.cpp"],capture_output=True,text=True,encoding='utf-8',errors='replace').stdout
    ls = src.split('\n')
    for i, L in enumerate(ls):
        if re.match(sig_pat, L) and i+1 < len(ls) and inp_type in ls[i+1]:
            j = i
            while j < len(ls) and ls[j] not in ('}', '}\n'):
                j += 1
            return ls[i:j+1]
    return None

def split_args(s):
    args, depth, cur = [], 0, ''
    for ch in s:
        if ch in '([{': depth += 1
        if ch in ')]}': depth -= 1
        if ch == ',' and depth == 0:
            args.append(cur.strip()); cur = ''
        else:
            cur += ch
    if cur.strip(): args.append(cur.strip())
    return args

def transform_fork_mha(fork_lines):
    # rewrite build_attn_mha(fork prefix...) calls to the union signature
    out = []
    i = 0
    while i < len(fork_lines):
        L = fork_lines[i]
        m = re.search(r'build_attn_mha\((.*)$', L)
        if m and L.count('(') == L.count(')'):
            inner = m.group(1)[:-2]  # strip ');
            args = split_args(inner)
            if len(args) >= 11 and args[3] != 'kq_mask':
                q,k,v,kq_b,kq_mask,kv_rows,sinks,v_mla,n,ks,il = args[:11]
                tail = args[11:]
                new = [q,k,v,kq_mask,kv_rows,kq_b,'nullptr',sinks,v_mla,n,ks,il,'nullptr','nullptr'] + tail
                indent = L[:L.index('build_attn_mha')]
                out.append(f"{indent}build_attn_mha({', '.join(new)});")
                i += 1
                continue
        out.append(L)
        i += 1
    return out

# 1) dualize build_attn definitions
regions = []
for i, L in enumerate(lines):
    if re.match(r'^ggml_tensor \* llm_graph_context::build_attn\($', L) and i+1 < len(lines):
        m = re.search(r'llm_graph_input_\w+', lines[i+1])
        if m: regions.append((i, m.group(0)))
for i, ty in sorted(regions, reverse=True):
    j = i
    while j < len(lines) and lines[j] != '}':
        j += 1
    up = ref_text("ee4671584", r'^ggml_tensor \* llm_graph_context::build_attn\($', ty)
    fk = ref_text("strix/master", r'^ggml_tensor \* llm_graph_context::build_attn\($', ty)
    repl = []
    if up: repl.extend(up)
    if fk and fk != up:
        repl.extend(transform_fork_mha(fk))
    lines[i:j+1] = repl
    print(f"build_attn[{ty}] {i+1} -> {'dual' if fk and fk!=up else 'single'}")

# 2) dualize build_attn_iswa_impl
for i, L in enumerate(lines):
    if L.startswith('static ggml_tensor * build_attn_iswa_impl('):
        j = i
        while j < len(lines) and lines[j] != '}':
            j += 1
        up = ref_text("ee4671584", r'^static ggml_tensor \* build_attn_iswa_impl\($', 'llm_graph_input_attn_kv_iswa')
        fk = ref_text("strix/master", r'^static ggml_tensor \* build_attn_iswa_impl\($', 'llm_graph_input_attn_kv_iswa')
        repl = []
        if up: repl.extend(up)
        if fk and fk != up:
            repl.extend(transform_fork_mha(fk))
        lines[i:j+1] = repl
        print(f"iswa_impl {i+1} -> {'dual' if fk and fk!=up else 'single'}")
        break

open(path, 'w', encoding='utf-8', errors='surrogateescape', newline='').write('\n'.join(lines))
print("written")
