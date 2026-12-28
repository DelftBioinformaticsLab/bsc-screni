import pandas as pd,glob
d=pd.concat(map(pd.read_csv,glob.glob("signed_forest/*.csv"))); d["design"]=d.sim.str[:-3]
d[["trees","min_leaf","depth"]]=d[["trees","min_leaf","depth"]].fillna(0).astype(int)
g=d.groupby(["design","k","split","trees","min_leaf","depth","weights"])[["auprc_ratio","avg_auprc","follows_change","plus_right","minus_right","cpu_s_per_cell"]].mean().round(3)
g["n"]=d.groupby(["design","k","split","trees","min_leaf","depth","weights"]).size(); pd.set_option("display.width",220); print(g.to_string())
