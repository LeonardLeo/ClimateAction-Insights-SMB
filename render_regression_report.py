"""Render the retained, rounded regression scores; no raw company data required."""
import json
from pathlib import Path

HEADER="<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 880 435\" role=\"img\" aria-labelledby=\"title desc\">\n<title id=\"title\">Model fit on companies excluded from training</title>\n<desc id=\"desc\">R squared for three models, compared across carbon and financial savings. Negative scores are below the evaluation-mean reference.</desc>\n<rect width=\"880\" height=\"435\" fill=\"#f6f3ed\"/>\n<g font-family=\"Arial,sans-serif\" fill=\"#20252e\">\n<text x=\"28\" y=\"38\" font-family=\"Georgia,serif\" font-size=\"27\">Model fit on unseen companies</text>\n<text x=\"28\" y=\"64\" font-size=\"15\">Held-out R² · 115,823 observations from 5,581 companies</text>"
def render(data):
    pieces=[HEADER]
    x=lambda v: 210+(v+.1)*1170
    for i in range(-1,5):
        v=i/10
        pieces.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="99" y2="365" stroke="{"#20252e" if i==0 else "#d5d0c7"}"/>')
        pieces.append(f'<text x="{x(v):.1f}" y="387" font-size="13" text-anchor="middle">{v:.1f}</text>')
    for j,key in enumerate(("carbon","financial")):
        y=105+j*140
        pieces.append(f'<text x="28" y="{y}" font-size="16" font-weight="bold">{key.title()} savings</text>')
        for i,m in enumerate(data["models"]):
            v=m[key];yy=y+12+i*35
            pieces.append(f'<text x="28" y="{yy+16}" font-size="14">{m["name"]}</text>')
            pieces.append(f'<rect x="{min(x(0),x(v)):.1f}" y="{yy}" width="{abs(x(v)-x(0)):.1f}" height="22" fill="{("#263cba" if i==1 else "#777788") if v>=0 else "#ac4624"}"/>')
            pieces.append(f'<text x="{x(v)+(7 if v>=0 else -7):.1f}" y="{yy+16}" font-size="14" text-anchor="{"start" if v>=0 else "end"}">{v:.4f}</text>')
    pieces.append('<text x="28" y="416" font-size="13" fill="#62616a">Higher R² is better. Below zero means worse than the evaluation-mean reference.</text></g></svg>')
    return "\n".join(pieces)+"\n"

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,default=Path("docs/evaluation/regression-summary.json"))
    p.add_argument("--output",type=Path,default=Path("docs/model-comparison.svg"))
    a=p.parse_args()
    a.output.write_text(render(json.loads(a.input.read_text())),encoding="utf-8")
