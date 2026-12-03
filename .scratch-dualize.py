import subprocess, re, sys
# Replace fused build_attn definition regions in merged llama-graph.cpp with
# clean UP + fork definition pairs.
path = r"src/llama-graph.cpp"
t = open(path, encoding='utf-8', errors='surrogateescape').read()
lines = t.split('\n')

def ref_def(ref, inp_type):
    src = subprocess.run(["git","show",f"{ref}:src/llama-graph.cpp"],capture_output=True,text=True,encoding='utf-8',errors='replace').stdout
    ls = src.split('\n')
    pat = re.compile(r'^ggml_tensor \* llm_graph_context::build_attn\($')
    for i, L in enumerate(ls):
        if pat.match(L) and i+1 < len(ls) and inp_type in ls[i+1]:
            j = i
            while j < len(ls) and ls[j] != '}':
                j += 1
            return '\n'.join(ls[i:j+1])
    return None

# merged regions: signature line index -> inp type
regions = []
for i, L in enumerate(lines):
    if re.match(r'^ggml_tensor \* llm_graph_context::build_attn\($', L) and i+1 < len(lines):
        m = re.search(r'llm_graph_input_\w+', lines[i+1])
        if m:
            regions.append((i, m.group(0)))
print("merged regions:", [(i, ty) for i, ty in regions])

# process bottom-up so indices stay valid
for i, ty in reversed(regions):
    j = i
    while j < len(lines) and lines[j] != '}':
        j += 1
    up = ref_def("ee4671584", ty)
    fk = ref_def("strix/master", ty)
    if up is None and fk is None:
        print("NO REFS for", ty); continue
    repl = []
    if up: repl.append(up)
    if fk and fk != up: repl.append(fk)
    if not repl: repl.append('\n'.join(lines[i:j+1]))
    lines[i:j+1] = '\n'.join(repl).split('\n')
    print(f"replaced {ty} region {i+1}-{j+1} with {'dual' if len(repl)==2 else 'single'}")

open(path, 'w', encoding='utf-8', errors='surrogateescape', newline='').write('\n'.join(lines))
