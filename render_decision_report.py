"""Render the recorded cohort-size comparison as an accessible SVG."""
import json
from pathlib import Path

def render(report):
    groups=[("Overall",report["overall"]),*[(k.title(),v) for k,v in report["by_cohort_size"].items()]]
    keys=["carbon","financial","capital"]
    colours=["#23634e","#9a6b36","#617f8b"]
    labels=["Carbon savings","Financial savings","Capital expenditure"]
    pieces=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 495" role="img" aria-labelledby="title desc">','<title id="title">Similarity weighting reduces held-company absolute error</title>','<desc id="desc">Percentage reduction in company-balanced mean absolute error relative to unweighted medians. Overall and three cohort-size groups.</desc>','<rect width="880" height="495" rx="12" fill="#f8faf6"/>','<g font-family="Arial,sans-serif" fill="#18392f">','<text x="28" y="35" font-size="21" font-weight="bold">Similarity weighting: retrospective diagnostic</text>','<text x="28" y="57" font-size="13">Company-balanced MAE reduction versus unweighted medians (%)</text>']
    # A signed scale prevents a future adverse result being drawn as a positive bar.
    all_values=[100*(1-v[k]["company_balanced_weighted_mae"]/v[k]["company_balanced_unweighted_mae"]) for _,v in groups if v.get("matched_outcomes") for k in keys]
    low=min(0,10*int(min(all_values)//10));high=max(60,10*(int(max(all_values)//10)+1))
    left,right=145,810
    def xpos(v):return left+(v-low)/(high-low)*(right-left)
    for tick in range(low,high+1,10):
        x=xpos(tick)
        pieces.append(f'<line x1="{x:.1f}" y1="83" x2="{x:.1f}" y2="420" stroke="#d5ddd4"/>')
        pieces.append(f'<text x="{x:.1f}" y="440" font-size="11" text-anchor="middle">{tick}%</text>')
    for j,(label,v) in enumerate(groups):
        y=92+j*82
        pieces.append(f'<text x="28" y="{y+30}" font-size="14" font-weight="bold">{label}</text>')
        if not v.get("matched_outcomes"):
            pieces.append(f'<text x="150" y="{y+30}" font-size="12">No matched outcomes</text>');continue
        for k,key in enumerate(keys):
            rate=100*(1-v[key]["company_balanced_weighted_mae"]/v[key]["company_balanced_unweighted_mae"])
            yy=y+k*21;start=min(xpos(0),xpos(rate));width=abs(xpos(rate)-xpos(0))
            pieces.append(f'<rect x="{start:.1f}" y="{yy}" width="{width:.1f}" height="15" rx="3" fill="{colours[k]}"/>')
            pieces.append(f'<text x="{xpos(rate)+(6 if rate>=0 else -6):.1f}" y="{yy+12}" font-size="11" text-anchor="{"start" if rate>=0 else "end"}">{rate:.1f}%</text>')
    for k,label in enumerate(labels):
        x=28+k*250
        pieces.append(f'<rect x="{x}" y="460" width="13" height="13" rx="2" fill="{colours[k]}"/><text x="{x+20}" y="471" font-size="12">{label}</text>')
    pieces.append('</g></svg>')
    return "\n".join(pieces)+"\n"

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("results-validation/decision-audit.json"))
    parser.add_argument("--output",type=Path,default=Path("results-validation/decision-audit.svg"))
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(render(json.loads(args.input.read_text())),encoding="utf-8")
