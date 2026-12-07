"""Local decision-support explorer of aggregate historical peer evidence."""
from pathlib import Path
import math
import argparse
from flask import Flask,render_template,request,Response,redirect,url_for
import pandas as pd
from climate_validation import SOURCE,load_frame,peer_evidence,GROUP,COHORT,CARBON,FINANCIAL,CAPEX

def create_app(frame=None, *, demo_mode=False):
    frame=load_frame(SOURCE) if frame is None else frame
    cohorts=frame.dropna(subset=[GROUP,*COHORT]).groupby(COHORT,observed=True)[GROUP].nunique()
    choices={}
    for (industry,geography),count in cohorts.items():
        if count>=5:choices.setdefault(str(industry),[]).append(str(geography))
    choices={i:sorted(g) for i,g in sorted(choices.items())}
    labels={i:i.split(": ",1)[-1].title() for i in choices}
    if not choices:raise ValueError("No eligible peer cohorts")
    app=Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"]=8192
    app.config["DEMO_MODE"]=demo_mode

    @app.get("/")
    def home():
        return redirect(url_for("workspace.index",**request.args.to_dict(flat=False)))

    @app.get("/classic")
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
        return render_template("climate.html",choices=choices,labels=labels,industry=industry,geography=geography,
                               employees=employees,emissions=emissions,rows=rows,error=error,searched=searched,
                               n_companies=int(cohorts.get((industry,geography),0)))
    from workspace import register_workspace
    register_workspace(app,frame)
    return app

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group()
    source.add_argument("--data",type=Path)
    source.add_argument("--demo",action="store_true",help="Run with invented sample records; no source file needed.")
    parser.add_argument("--port",type=int,default=8060)
    args=parser.parse_args()
    if args.demo:
        from demo_data import demo
        frame=demo()
    else:
        frame=load_frame(args.data or SOURCE)
    print(f"Open http://127.0.0.1:{args.port}/workspace")
    create_app(frame,demo_mode=args.demo).run(host="127.0.0.1",port=args.port,debug=False)
