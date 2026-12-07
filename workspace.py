"""Local comparison workspace. No remote storage or raw-record exports."""
from flask import Blueprint, render_template, request, url_for
from decision_engine import EvidenceIndex, Profile, PRESETS

PAGE_SIZE=6
PRIORITIES={"balanced":"Balanced","carbon":"Carbon reduction","financial":"Financial savings","capital":"Lower capital cost"}
SORTS={"rank":"Priority rank","carbon":"Carbon savings","financial":"Financial savings","capital":"Capital cost","support":"Evidence support"}

def shared_ranges(rows):
    """Place each historical quartile range on a shared per-outcome scale."""
    for key in ("carbon","financial","capital"):
        if not rows:continue
        lo=min(r[key]["q1"] for r in rows)
        hi=max(r[key]["q3"] for r in rows)
        for row in rows:
            values=row[key]
            positions=[50.0]*3 if hi==lo else [100*(values[k]-lo)/(hi-lo) for k in ("q1","median","q3")]
            values["range_plot"]={"left":positions[0],"width":positions[2]-positions[0],"mid":positions[1],"lo":lo,"hi":hi}
    return rows

def register_workspace(app,frame):
    ix=EvidenceIndex(frame)
    bp=Blueprint("workspace",__name__)
    choices={}
    for industry,geography in sorted(ix.cohorts):
        choices.setdefault(industry,[]).append(geography)
    labels={i:i.split(": ",1)[-1].title() for i in choices}
    @bp.get("/workspace")
    def index():
        args=request.args
        industry=args.get("industry",next(iter(choices),""))
        geography=args.get("geography",choices.get(industry,[""])[0])
        values={"industry":industry,"geography":geography,"employees":args.get("employees","50"),
                "emissions":args.get("emissions","100"),"priority":args.get("priority","balanced"),
                "budget":args.get("budget",""),"support":args.get("support","5")}
        query=args.get("q","").strip()[:120]
        sort=args.get("sort","rank")
        error=None; result=None; comparison=[]; rows=[]; page=1; pages=1; total=0
        searched="employees" in args
        try:
            if searched:
                if sort not in SORTS:raise ValueError("Choose a valid sort order.")
                p=Profile(industry,geography,float(values["employees"]),float(values["emissions"]),
                          values["priority"],float(values["budget"]) if values["budget"] else None,
                          int(values["support"]))
                result=ix.compare(p)
                all_rows=result["rows"]
                selected=list(dict.fromkeys(n for n in args.getlist("selected") if n))
                if selected:
                    if not 2<=len(selected)<=3:raise ValueError("Choose two or three initiatives to compare.")
                    available={r["initiative"]:r for r in all_rows}
                    if not all(n in available for n in selected):raise ValueError("A selected initiative is no longer eligible. Choose again.")
                    comparison=shared_ranges([available[n] for n in selected])
                rows=[r for r in all_rows if query.casefold() in r["initiative"].casefold()]
                key={"rank":lambda r:r["rank"],"carbon":lambda r:-r["carbon"]["median"],
                     "financial":lambda r:-r["financial"]["median"],"capital":lambda r:r["capital"]["median"],
                     "support":lambda r:-r["effective_companies"]}[sort]
                rows.sort(key=lambda r:(key(r),r["rank"]))
                total=len(rows); pages=max(1,(total+PAGE_SIZE-1)//PAGE_SIZE)
                page=max(1,min(pages,int(args.get("page","1"))))
                rows=rows[(page-1)*PAGE_SIZE:page*PAGE_SIZE]
        except (ValueError,OverflowError) as exc:
            error=str(exc)
            result=None
        def page_url(n):
            return url_for("workspace.index",**values,q=query,sort=sort,page=n)
        return render_template("workspace.html",choices=choices,labels=labels,values=values,
            priorities=PRIORITIES,sorts=SORTS,query=query,sort=sort,error=error,result=result,
            comparison=comparison,rows=rows,page=page,pages=pages,total=total,page_url=page_url,
            searched=searched)
    app.register_blueprint(bp)
