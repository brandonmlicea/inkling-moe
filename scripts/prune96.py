# usage: prune96.py <in.gguf> <out.gguf> <prior.txt> <drop per layer>
# removes from every MoE layer the experts the prior (reasoning, code and sci-fi routing) uses least, so the file is smaller
# expert tensors are [.., .., n_expert] and each expert's bytes are contiguous, the router is [n_embd, n_expert]
import sys
sys.path.insert(0, 'llama.cpp/gguf-py')  # run it from the folder that holds your llama.cpp clone
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGUFValueType

src, dst, prior_path, drop = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
r = GGUFReader(src)
arch = r.fields['general.architecture'].contents()
n_expert = r.fields[f'{arch}.expert_count'].contents()
prior = [list(map(float, l.split())) for l in open(prior_path) if l.strip()]
keep = {il: sorted(np.argsort(row)[::-1][:n_expert - drop]) for il, row in enumerate(prior)}

w = GGUFWriter(dst, arch, use_temp_file=False)
for name, f in r.fields.items():
    if name.startswith('GGUF.') or name == 'general.architecture':
        continue
    value = f.contents()
    if name == f'{arch}.expert_count':
        value = n_expert - drop
    vtype = f.types[0]
    if vtype == GGUFValueType.ARRAY:
        w.add_key_value(name, value, vtype, sub_type=f.types[-1])
    else:
        w.add_key_value(name, value, vtype)

for t in r.tensors:
    data = t.data
    parts = t.name.split('.')
    il = int(parts[1]) if parts[0] == 'blk' else -1
    is_expert = il >= 0 and ('_exps' in t.name or 'exp_probs_b' in t.name or 'ffn_gate_inp' in t.name) and int(t.shape[-1]) == n_expert
    shape = [int(x) for x in t.shape]
    if is_expert:
        k = np.array(keep[il])
        data = np.ascontiguousarray(data.reshape(n_expert, -1)[k]).reshape(data.shape[:0] + (len(k),) + data.shape[1:]) if data.ndim > 1 else data[k]
        shape[-1] = len(k)
    w.add_tensor(t.name, data, raw_shape=data.shape, raw_dtype=t.tensor_type)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file(progress=True)
w.close()
print(f'kept {n_expert - drop} of {n_expert} experts per layer')
