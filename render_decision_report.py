"""Render the recorded cohort-size comparison as an accessible SVG."""
import json
from pathlib import Path

def render(report):
    groups=[("Overall",report["overall"]),*[(k.title(),v) for k,v in report["by_cohort_size"].items()]]
    keys=["carbon","financial","capital"]
    colours=["#263cba","#ac4624","#66677a"]
    labels=["Carbon savings","Financial savings","Capital expenditure"]
    pieces=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 495" role="img" aria-labelledby="title desc">','<title id="title">Historical estimation error falls with similarity weighting</title>','<desc id="desc">Percentage reduction in company-balanced mean absolute error relative to unweighted medians. Overall and three cohort-size groups.</desc>','<rect width="880" height="495" fill="#f6f3ed"/>','<g font-family="Arial,sans-serif" fill="#20252e">','<text x="28" y="38" font-size="27" font-family="Georgia,serif">Similar companies, lower estimation error</text>','<text x="28" y="62" font-size="15">Reduction in mean absolute error vs. unweighted peer medians (%)</text>']
    # A signed scale prevents a future adverse result being drawn as a positive bar.
    all_values=[100*(1-v[k]["company_balanced_weighted_mae"]/v[k]["company_balanced_unweighted_mae"]) for _,v in groups if v.get("matched_outcomes") for k in keys]
    low=min(0,10*int(min(all_values)//10));high=max(60,10*(int(max(all_values)//10)+1))
    left,right=145,785
    def xpos(v):return left+(v-low)/(high-low)*(right-left)
    for tick in range(low,high+1,10):
        x=xpos(tick)
        pieces.append(f'<line x1="{x:.1f}" y1="83" x2="{x:.1f}" y2="420" stroke="#d5d0c7"/>')
        pieces.append(f'<text x="{x:.1f}" y="440" font-size="13" text-anchor="middle">{tick}%</text>')
    for j,(label,v) in enumerate(groups):
        y=92+j*82
        pieces.append(f'<text x="28" y="{y+30}" font-size="16" font-weight="bold">{label}</text>')
        if not v.get("matched_outcomes"):
            pieces.append(f'<text x="150" y="{y+30}" font-size="14">No matched outcomes</text>');continue
        for k,key in enumerate(keys):
            rate=100*(1-v[key]["company_balanced_weighted_mae"]/v[key]["company_balanced_unweighted_mae"])
            yy=y+k*21;start=min(xpos(0),xpos(rate));width=abs(xpos(rate)-xpos(0))
            pieces.append(f'<rect x="{start:.1f}" y="{yy}" width="{width:.1f}" height="15" fill="{colours[k]}"/>')
            pieces.append(f'<text x="{xpos(rate)+(6 if rate>=0 else -6):.1f}" y="{yy+12}" font-size="13" text-anchor="{"start" if rate>=0 else "end"}">{rate:.1f}%</text>')
    for k,label in enumerate(labels):
        x=28+k*250
        pieces.append(f'<rect x="{x}" y="460" width="13" height="13" rx="2" fill="{colours[k]}"/><text x="{x+20}" y="471" font-size="14">{label}</text>')
    pieces.append('</g></svg>')
    return "\n".join(pieces)+"\n"

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("results-validation/decision-audit.json"))
    parser.add_argument("--output",type=Path,default=Path("results-validation/decision-audit.svg"))
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(render(json.loads(args.input.read_text())),encoding="utf-8")
