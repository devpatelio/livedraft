import sys, collections, fleet_stream
for s in (0, 1, 2):
    B = fleet_stream.build(s)
    for c in ("0", "0.05", "0.15", "0.3", "0.6", "back0.6"):
        S, H, N, HR, AL, _ = fleet_stream.steady(s, c); assert H == B[1] and HR == B[3]
        new = [x[0] in N for x in S]; k = collections.Counter(x[0] for x in S); print(s, c, len(S), "new share by sixth", [round(sum(new[i * 232:(i + 1) * 232]) / 232, 2) for i in range(6)], "incumbents", sorted(k[n] for n in H), "new", [k[n] for n in N])
