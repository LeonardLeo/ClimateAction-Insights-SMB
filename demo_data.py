"""Deterministic invented company records for safe local demonstrations."""
import pandas as pd
import numpy as np
from climate_validation import GROUP,CARBON,FINANCIAL,CAPEX

def demo():
    rng=np.random.default_rng(42)
    scenarios=[("LED lighting retrofit",8,4200,6000),("Heat recovery",21,7800,18000),
        ("Electric fleet transition",35,12000,52000),("Building insulation",17,5300,23000),
        ("Compressed air optimisation",13,6100,9000),("Solar photovoltaic system",29,9900,35000),
        ("Smart energy controls",11,4900,7500),("High-efficiency motors",15,7100,14000),
        ("Process heat electrification",45,3000,73000)]
    rows=[]
    for i in range(42):
        for j,(name,c,f,k) in enumerate(scenarios):
            if (i+j)%7==0:continue
            rows.append({GROUP:i,"industry_name":"Manufacturing (illustrative)","geography_name":"Example region",
                "initiative_name":name,"employees":20+i*3,"emissions_t_CO2e":25+i*4,
                CARBON:float(c*rng.uniform(.5,1.6)),FINANCIAL:float(f*rng.uniform(-.3,1.7)),CAPEX:float(k*rng.uniform(.65,1.35))})
    return pd.DataFrame(rows)

