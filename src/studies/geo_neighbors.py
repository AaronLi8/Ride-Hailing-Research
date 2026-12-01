"""Approximate geographic adjacency from trip distances.

The TLC zone shapefile is not reachable from this session, so proximity is
estimated from the data: the mean trip distance between two zones proxies the
road distance between them. Zones that are physically adjacent have the
shortest typical trips between them -- a different notion from FLOW adjacency,
which picks high-volume pairs however far apart (JFK <-> Midtown).

Writes out/od_distance.parquet
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import config as C, zones

acc = None
for m in C.TRAIN_MONTHS:
    d = pd.read_parquet(C.TRIPS / f"yellow_{m}.parquet",
        columns=["zone","do_zone","payment_type","trip_distance"]).query(C.PRIMARY_POPULATION)
    g = d.groupby(["zone","do_zone"]).trip_distance.agg(n="size", s="sum")
    acc = g if acc is None else acc.add(g, fill_value=0)
    del d
acc.reset_index().to_parquet(C.OUT/"od_distance.parquet")
F = acc.reset_index()
sym = (pd.concat([F.rename(columns={"zone":"a","do_zone":"b"}),
                  F.rename(columns={"zone":"b","do_zone":"a"})])
         .groupby(["a","b"], as_index=False)[["n","s"]].sum())
sym = sym[(sym.a != sym.b) & (sym.n >= 50)]
sym["dist"] = sym.s/sym.n
L = zones.lookup().set_index("zone").zone_name
geo = sym.sort_values("dist").groupby("a").head(5).rename(
        columns={"a":"zone","b":"nbr"})[["zone","nbr","dist","n"]]
geo.to_parquet(C.OUT/"geo_neighbors.parquet")
print("GEOGRAPHIC neighbours (shortest mean trip distance, >=50 trips):")
for z in (161, 132, 237, 7):
    s = geo[geo.zone == z]
    print(f"  {L.get(z,'?'):26} -> " + ", ".join(
        f"{L.get(int(r.nbr),'?')} ({r.dist:.1f}mi)" for r in s.itertuples()))
print("\nFLOW neighbours, for contrast:")
FF = pd.read_parquet(C.OUT/"od_flow.parquet").reset_index()
s2 = (pd.concat([FF.rename(columns={"zone":"a","do_zone":"b"})[["a","b","n"]],
                 FF.rename(columns={"zone":"b","do_zone":"a"})[["a","b","n"]]])
        .groupby(["a","b"], as_index=False).n.sum())
s2 = s2[s2.a != s2.b].sort_values("n", ascending=False).groupby("a").head(5)
for z in (161, 132, 237, 7):
    s = s2[s2.a == z]
    print(f"  {L.get(z,'?'):26} -> " + ", ".join(L.get(int(r.b),'?') for r in s.itertuples()))
ov = (geo.merge(s2.rename(columns={"a":"zone","b":"nbr"}), on=["zone","nbr"])
        .groupby("zone").size())
print(f"\noverlap between the two neighbour sets: mean {ov.reindex(geo.zone.unique()).fillna(0).mean():.2f} of 5")
