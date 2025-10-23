"""
Analyze the EN VTuber collaboration graph and highlight important players.

Inputs:
  data/nodes.csv  (login, depth)
  data/edges.csv  (source_login, target_login, weight)

Outputs:
  out/centrality_all.csv         # degree, weighted degree, pagerank, betweenness
  out/top_by_pagerank.csv
  out/top_by_weighted_degree.csv
  out/top_by_betweenness.csv
  out/top_by_combined.csv        # blended importance score
  figures/graph_pagerank.png     # nodes sized by PageRank, labels for top-K
  figures/bar_top_combined.png   # bar chart of top-K by combined score
  graph.gexf                     # (optional) Gephi export
"""

from pathlib import Path
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
OUT_DIR = Path("out")
FIG_DIR = Path("figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

NODES = DATA_DIR / "nodes.csv"
EDGES = DATA_DIR / "edges.csv"

TOP_K = 12           # how many labels/bars you want to show prominently
SCALE = 3500         # node size multiplier for PageRank
MIN_NODE_SIZE = 120  # minimum node size so small ones are still clickable

# ---------------- Load & build graph ----------------
nodes = pd.read_csv(NODES)
edges = pd.read_csv(EDGES)

if not {"login","depth"}.issubset(nodes.columns):
    raise SystemExit("nodes.csv must contain columns: login, depth")
if not {"source_login","target_login","weight"}.issubset(edges.columns):
    raise SystemExit("edges.csv must contain: source_login, target_login, weight")

G = nx.Graph()
for _, r in nodes.iterrows():
    G.add_node(r["login"], depth=int(r["depth"]))

for _, r in edges.iterrows():
    a, b, w = str(r["source_login"]), str(r["target_login"]), float(r["weight"])
    if a == b:
        continue
    if G.has_edge(a, b):
        G[a][b]["weight"] += w
    else:
        G.add_edge(a, b, weight=w)

# If the graph is disconnected, focusing on the giant component makes the viz cleaner
if not nx.is_connected(G):
    # keep the largest connected component for plots (save metrics for all nodes though)
    gcc_nodes = max(nx.connected_components(G), key=len)
    G_gcc = G.subgraph(gcc_nodes).copy()
else:
    G_gcc = G

# ---------------- Centralities (importance) ----------------
deg_cent = nx.degree_centrality(G)  # unweighted degree-based centrality
wdeg = {n: sum(d["weight"] for _,_,d in G.edges(n, data=True)) for n in G.nodes()}

# PageRank with SciPy fallback
try:
    import scipy  # noqa: F401
    pr = nx.pagerank(G, weight="weight")
except ImportError:
    print("⚠️ SciPy not found — using pure-Python PageRank (slower).")
    pr = nx.pagerank(G, weight="weight", alpha=0.85, tol=1e-6)

# Betweenness on the GCC for speed (then fill 0 for isolated nodes)
# Weighted betweenness uses 'weight' as distance → invert by using 1/weight in a temp graph
H = nx.Graph()
for u, v, d in G_gcc.edges(data=True):
    # interpret higher weight (more collabs) as a "stronger/shorter" connection
    w = d.get("weight", 1.0)
    H.add_edge(u, v, weight=1.0/max(w, 1e-9))
btw_gcc = nx.betweenness_centrality(H, weight="weight", normalized=True)
btw = {n: btw_gcc.get(n, 0.0) for n in G.nodes()}  # 0 for nodes outside GCC

# ---------------- Combined Importance Score ----------------
# Normalize (min-max) each metric to [0,1], then average
df = pd.DataFrame({
    "login": list(G.nodes()),
    "depth": [G.nodes[n].get("depth") for n in G.nodes()],
    "degree_centrality": [deg_cent.get(n, 0.0) for n in G.nodes()],
    "weighted_degree":   [wdeg.get(n, 0.0) for n in G.nodes()],
    "pagerank":          [pr.get(n, 0.0) for n in G.nodes()],
    "betweenness":       [btw.get(n, 0.0) for n in G.nodes()],
})

def mm(col):
    lo, hi = col.min(), col.max()
    if hi - lo <= 0:
        return col*0.0
    return (col - lo) / (hi - lo)

df["z_deg"]  = mm(df["degree_centrality"])
df["z_wdeg"] = mm(df["weighted_degree"])
df["z_pr"]   = mm(df["pagerank"])
df["z_btw"]  = mm(df["betweenness"])

# You can tweak weights here if you want to favor certain notions of “importance”
df["combined_score"] = (df["z_pr"]*0.45 +
                        df["z_wdeg"]*0.30 +
                        df["z_btw"]*0.15 +
                        df["z_deg"]*0.10)

# Sorts & saves
df.sort_values("combined_score", ascending=False, inplace=True)
df.to_csv(OUT_DIR / "centrality_all.csv", index=False)

df.head(TOP_K).to_csv(OUT_DIR / "top_by_combined.csv", index=False)
df.sort_values("pagerank", ascending=False).head(TOP_K).to_csv(OUT_DIR / "top_by_pagerank.csv", index=False)
df.sort_values("weighted_degree", ascending=False).head(TOP_K).to_csv(OUT_DIR / "top_by_weighted_degree.csv", index=False)
df.sort_values("betweenness", ascending=False).head(TOP_K).to_csv(OUT_DIR / "top_by_betweenness.csv", index=False)

print("Wrote centrality tables to:", OUT_DIR)

# ---------------- Figure 1: Network (sized by PageRank, labeled top-K) ----------------
# Color by crawl depth for quick context
depths = {n: G.nodes[n].get("depth", 0) for n in G.nodes()}
unique_depths = sorted(set(depths.values()))
palette = {d: plt.cm.tab10(i % 10) for i, d in enumerate(unique_depths)}
node_color = [palette[depths[n]] for n in G_gcc.nodes()]

# Size by PageRank on GCC (non-GCC nodes are hidden in this plot)
sizes = [max(MIN_NODE_SIZE, pr.get(n, 0.0)*SCALE) for n in G_gcc.nodes()]

plt.figure(figsize=(12, 9))
pos = nx.spring_layout(G_gcc, seed=42, weight="weight")
edge_w = [G_gcc[u][v]["weight"] for u, v in G_gcc.edges()]
nx.draw_networkx_edges(G_gcc, pos, width=edge_w, alpha=0.25)
nx.draw_networkx_nodes(G_gcc, pos, node_size=sizes, node_color=node_color, linewidths=0.5, edgecolors="black")

# Label top-K by combined score (in GCC)
top_names = set(df["login"].head(TOP_K))
labels = {n: n for n in G_gcc.nodes() if n in top_names}
nx.draw_networkx_labels(G_gcc, pos, labels=labels, font_size=10)

plt.title("EN VTuber Collaboration — importance emphasized (size=PageRank, color=depth)")
plt.axis("off")
fig_path = FIG_DIR / "graph_pagerank.png"
plt.tight_layout()
plt.savefig(fig_path, dpi=220)
print("Wrote figure:", fig_path)

# ---------------- Figure 2: Bar chart (Top-K by combined importance) ----------------
top = df.head(TOP_K).copy()
plt.figure(figsize=(10, 6))
plt.barh(top["login"][::-1], top["combined_score"][::-1])
plt.xlabel("Combined importance score")
plt.title(f"Top {TOP_K} channels by combined importance")
plt.tight_layout()
bar_path = FIG_DIR / "bar_top_combined.png"
plt.savefig(bar_path, dpi=220)
print("Wrote figure:", bar_path)

# ---------------- Optional: Gephi export ----------------
try:
    nx.write_gexf(G, "graph.gexf")
    print("Wrote Gephi file: graph.gexf (open in Gephi for interactive layout & styling)")
except Exception as e:
    print("Gephi export skipped:", e)
