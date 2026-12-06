"""Local decision-support explorer of aggregate historical peer evidence."""
from pathlib import Path
import math
from flask import Flask,render_template,request,Response
import pandas as pd
from climate_validation import SOURCE,load_frame,peer_evidence,GROUP,COHORT,CARBON,FINANCIAL,CAPEX

def create_app(frame=None):
    frame=load_frame(SOURCE) if frame is None else frame
    cohorts=frame.dropna(subset=[GROUP,*COHORT]).groupby(COHORT,observed=True)[GROUP].nunique()
    choices={str(i):sorted(str(g) for (_,g),n in cohorts.items() if _==i and n>=5) for i in cohorts.index.get_level_values(0).unique()}
    choices={i:g for i,g in sorted(choices.items()) if g}
    if not choices:raise ValueError("No eligible peer cohorts")
    app=Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"]=8192

    @app.get("/")
    def index():
        industry=request.args.get("industry",next(iter(choices)))
        if industry not in choices:industry=next(iter(choices))
        geography=request.args.get("geography",choices[industry][0])
        if geography not in choices[industry]:geography=choices[industry][0]
        error=None;rows=[];searched="employees" in request.args or "emissions" in request.args
        employees=request.args.get("employees","50")
        emissions=request.args.get("emissions","100")
        if searched:
            try:
                e,c=float(employees),float(emissions)
                if not math.isfinite(e) or not math.isfinite(c) or not 1<=e<=1e7 or not 0<=c<=1e12:
                    raise ValueError("Enter 1–10,000,000 employees and nonnegative finite emissions.")
                rows=peer_evidence(frame,industry,geography,e,c)
            except ValueError as exc:error=str(exc)
        return render_template("climate.html",choices=choices,industry=industry,geography=geography,
                               employees=employees,emissions=emissions,rows=rows,error=error,searched=searched,
                               n_companies=int(cohorts.get((industry,geography),0)))
    return app

if __name__=="__main__":
    create_app().run(host="127.0.0.1",port=8060,debug=False)
