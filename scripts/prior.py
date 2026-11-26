# usage: prior.py <out> <stats files...>: the prior is the mean of each domain's per-layer routing shares
import sys
out, files = sys.argv[1], sys.argv[2:]
shares = []
for f in files:
    rows = [[float(x) for x in l.split()] for l in open(f).read().splitlines()[1:] if l.strip()]
    shares.append([[x/sum(r) for x in r] for r in rows])
with open(out, 'w') as o:
    for il in range(len(shares[0])):
        o.write(' '.join(f'{sum(s[il][e] for s in shares)/len(shares):g}' for e in range(len(shares[0][il]))) + '\n')
