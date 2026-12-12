"""Build reports/reproduction_report.html and .pdf from reports/data/ (run collect_results.py first).

    .venv/bin/python scripts/build_report.py
"""
import base64
import io
import subprocess
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from mouseauth import report as R  # noqa: E402

OUT = Path("reports")
summary = R.load_summary()
cmp = R.comparison_table(summary)


def img(fig, width: int = 100) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return f'<img style="width:{width}%" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def o(mode, variant, auth="iforest"):
    r = R.ours(summary, mode, variant, auth)
    return f"{r.auc_mean:.2f} ± {r.auc_std:.2f}", f"{r.eer_mean:.2f} ± {r.eer_std:.2f}"


VERDICT_CLASS = {"matches": "ok", "close": "close"}

cmp_rows = "\n".join(
    f"<tr class='{VERDICT_CLASS.get(r.verdict, 'bad')}'><td>{r.claim}</td><td>{r.paper_auc:.2f}</td><td>{r.paper_eer:.2f}</td>"
    f"<td>{r.our_auc:.2f} ± {r.our_auc_std:.2f}</td><td>{r.our_eer:.2f} ± {r.our_eer_std:.2f}</td><td>{r.verdict}</td></tr>"
    for r in cmp.itertuples()
)

proto_rows = ""
for v in ["full", "lstm", "full_noskip", "full_embed"]:
    cells = "".join(f"<td>{o(m, v)[0]}</td><td>{o(m, v)[1]}</td>" for m in ["paper", "session", "official"])
    proto_rows += f"<tr><td>{R.VARIANT_LABEL[v]}</td>{cells}</tr>"

auth_rows = ""
for v in ["full", "lstm", "full_noskip"]:
    cells = "".join(f"<td>{o('paper', v, a)[1]}</td>" for a in ["iforest", "ocsvm", "centroid", "iforest_pca"])
    auth_rows += f"<tr><td>{R.VARIANT_LABEL[v]}</td>{cells}</tr>"

html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Reproduction report: spatiotemporal mouse dynamics authentication on Balabit</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm; }}
  body {{ font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d1d1f; max-width: 820px; margin: auto; }}
  h1 {{ font-size: 18pt; margin-bottom: 2px; }}
  h2 {{ font-size: 13pt; border-bottom: 1px solid #ccc; padding-bottom: 3px; margin-top: 22px; }}
  h3 {{ font-size: 11pt; margin-bottom: 4px; }}
  .sub {{ color: #555; margin-top: 0; }}
  table, img {{ page-break-inside: avoid; }}
  pre {{ white-space: pre-wrap; word-break: break-all; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 9pt; margin: 8px 0 12px; }}
  th, td {{ border: 1px solid #d0d0d0; padding: 4px 6px; text-align: left; }}
  th {{ background: #f2f2f2; }}
  tr.ok td {{ background: #e3f4e8; }} tr.close td {{ background: #fff4d6; }} tr.bad td {{ background: #fde4e4; }}
  img {{ max-width: 100%; display: block; margin: 6px auto 4px; }}
  .box {{ background: #f6f8fa; border-left: 4px solid #3b6fb6; padding: 8px 12px; margin: 10px 0; }}
  .note {{ font-size: 8.5pt; color: #555; }}
  code {{ font-size: 9pt; background: #f2f2f2; padding: 0 3px; }}
  .pb {{ page-break-before: always; }}
  ul {{ margin-top: 4px; }}
</style></head><body>

<h1>Reproduction report</h1>
<p class="sub"><b>Paper:</b> X. Tao, Y. Huang, J. Liu, T. Wang, W. Zhao, C. Wang, J. Fu. <i>User identity authentication via
spatiotemporal mouse dynamics modeling.</i> Computer Networks 287 (2026) 112502.<br>
<b>Dataset:</b> Balabit Mouse Dynamics Challenge &nbsp;·&nbsp; <b>Date:</b> {date.today():%d %B %Y}</p>

<div class="box">
<b>Summary.</b> We implemented the full method from the paper's description; no code was released, and several details
had to be inferred. The paper's <b>baseline and ablation pattern reproduce</b>: plain LSTM EER 5.23% vs 5.21% reported,
and the same ranking of components. The <b>headline result does not</b>: our sLSTM-MixConv + iForest gets
<b>98.19% AUC / 6.15% EER</b> against the reported <b>99.45% / 2.87%</b>. Removing the
switching gate's input shortcut brings this to <b>98.94% / 4.56%</b>, our best result with the paper's architecture and scorer. A different setup (plain LSTM features +
one-class SVM) reaches <b>99.36% / 3.20%</b>. All of these numbers come from the paper's own evaluation protocol, which lets
near-identical windows from one session appear in both training and test. Under stricter protocols, EER rises to
<b>11–14%</b> (session-disjoint split) and <b>15–19%</b> (Balabit's official labelled test set).
</div>

<h2>1. What was implemented</h2>
<table>
<tr><th>Stage</th><th>As in the paper</th><th>Detail we had to choose</th></tr>
<tr><td>Input</td><td>Balabit mouse events, windows of 160 actions</td><td>12 features per event: dx, dy, dt, vx, vy, event type (6), right button. Windows overlap 80% (stride 32)</td></tr>
<tr><td>sLSTM</td><td>LSTM, 128 units, switching gate <code>hs = (1−s)·x + s·h</code></td><td>x (12-dim) projected to 128 so the equation is well-defined</td></tr>
<tr><td>MixConv</td><td>Multi-scale depthwise convolution, 32 channels</td><td>Kernels 3/5/7/9, 8 channels each</td></tr>
<tr><td>Fusion</td><td>Concatenate → Linear → feature vector</td><td>128-dim, mean/average pooling over time</td></tr>
<tr><td>Extractor training</td><td>AdamW, lr 0.002, batch 64, 100 epochs, early stop 5</td><td>Objective not stated: trained as a user classifier, head removed</td></tr>
<tr><td>Authentication</td><td>One Isolation Forest per user</td><td>100 trees; threshold swept for ROC / EER</td></tr>
<tr><td>Evaluation</td><td>Random 80/20 split per user, AUC and EER averaged over users</td><td>The 20% split again 50/50 into enrollment / test; 3 repeats</td></tr>
</table>
<p class="note">Model size: 113,728 parameters (paper: 114.4k). Hardware: Apple M5 Pro laptop, PyTorch 2.15 (paper: Tesla V100).
Full list of assumptions: <code>docs/gaps.md</code> in the repository.</p>

<h2>2. Results against the paper (Balabit, paper protocol)</h2>
<p>Mean ± standard deviation over 3 random repeats. <b>Verdict rule:</b> <i>matches</i> = within 0.5 AUC points and 1.0 EER
point of the paper; <i>close</i> = within 1.5 / 2.5; otherwise <i>differs</i>.</p>
<table>
<tr><th>Claim</th><th>Paper AUC %</th><th>Paper EER %</th><th>Our AUC %</th><th>Our EER %</th><th>Verdict</th></tr>
{cmp_rows}
</table>
{img(R.fig_ablation(summary))}

<h3>Training behaviour (paper Figs. 9 and 10)</h3>
{img(R.fig_training_curves(("full", "lstm")))}
<p>The full model is the better <i>classifier</i>: validation accuracy 97.9% against 97.2% for LSTM, averaged over 3 runs.
The paper's claim that sLSTM trains better holds here.</p>
{img(R.fig_grad_norms(("lstm", "no_mixconv")))}
<p>The paper reports LSTM gradient spikes above 20 that sLSTM avoids. We see spikes in both
(LSTM max 21–53, sLSTM 22–31 across runs), so this claim only partly reproduces.</p>

<h2>3. Why the headline number differs</h2>

<h3>3a. The switching gate's input shortcut</h3>
<p>The term <code>(1−s)·x</code> in Eq. 10 copies the raw input into the features. Removing it (<i>full_noskip</i>)
improves the full model in every protocol we tested: EER 6.15 → 4.56 in the paper protocol, 13.62 → 11.80 with the session split,
and 18.93 → 17.27 on the official test set. The paper's exact formulation may differ from our reading, because it does not
say how the 12-dim input and 128-dim state are combined.</p>
<p>A second fix keeps Eq. 10 as written: embed the input to 128 dims before the sLSTM (<i>full_embed</i>). In the paper protocol it
reaches {o('paper', 'full_embed')[0]} AUC and {o('paper', 'full_embed')[1]} EER, level with removing the shortcut. It has 188k parameters
against the paper's 114.4k, so it is probably not the authors' exact design. On the stricter protocols the two fixes are within noise of
each other (table in 3c), so we prefer the smaller model without the shortcut.</p>

<h3>3b. The choice of authenticator</h3>
<table><tr><th>EER % (paper protocol)</th><th>Isolation Forest (paper)</th><th>One-class SVM</th><th>Distance to user mean</th><th>PCA + iForest</th></tr>
{auth_rows}</table>

<h3>3c. Window overlap and the evaluation protocol</h3>
{img(R.fig_overlap(), 55)}
<p>With the paper's random split, overlapping windows put near-copies of test windows into training. Overlap alone halves
the EER. The paper does not say whether its windows overlap.</p>
{img(R.fig_protocols(summary))}
<table><tr><th rowspan="2">Model (iForest)</th><th colspan="2">Paper split</th><th colspan="2">Session split</th><th colspan="2">Official test set</th></tr>
<tr><th>AUC %</th><th>EER %</th><th>AUC %</th><th>EER %</th><th>AUC %</th><th>EER %</th></tr>
{proto_rows}</table>
<p class="note">Session split: each recorded session is used for only one of training, enrollment or testing.
Official test set: Balabit's 816 labelled test sessions (411 genuine, 405 impostor), scored per session; the paper did not use it.</p>

<h3>3d. Overfitting</h3>
<p>On unseen sessions the classifier's accuracy drops from about 93% (training) to 81% (validation) for the full model. We tried early
stopping on whole held-out sessions, dropout and stronger weight decay (session split, no-shortcut model). None helped:
EER went from 11.80% to 16.42% and 16.47%, because training then stopped after 1–5 epochs, and on less data.</p>

<h2>4. Conclusions</h2>
<ul>
<li>The method can be implemented as described and works; its components rank as the paper says.</li>
<li>The reported 99.45% / 2.87% was not reproduced with the paper's architecture (98.19% / 6.15% as written,
98.94% / 4.56% without the gate's shortcut). Two unstated details
explain much of the gap: how the switching gate combines input and state, and window overlap combined with a random split.</li>
<li>Numbers close to the paper's are reachable (99.36% / 3.20%) with plain LSTM features and a one-class SVM.</li>
<li>For realistic continuous authentication (new sessions, labelled attacks), expect roughly 11–19% EER per 160-event decision.</li>
</ul>

<h2>5. Not yet covered</h2>
<ul>
<li>Window-size sweep 32–224 (paper Figs. 11–12)</li>
<li>FLOPs and authentication time (paper Table 3)</li>
<li>Feature clustering plot (paper Fig. 7)</li>
<li>Other Table 3 baselines: 2D-CNN, GBM, RF, FCN, ECA-TCN, AcLSTM-CNN</li>
<li>SapiMouse dataset (implemented, set aside for now)</li>
</ul>

<h2>6. How to reproduce</h2>
<pre style="font-size:8.5pt;background:#f6f8fa;padding:8px">bash scripts/download_data.sh
.venv/bin/mouseauth run --mode all --variant all --repeats 3 --stride 32 --quiet --out results/full
.venv/bin/mouseauth run --mode paper   --variant full,lstm,full_noskip --auth all --repeats 3 --stride 32 --out results/diag
.venv/bin/mouseauth run --mode session --variant full,lstm,full_noskip --auth all --repeats 3 --stride 32 --out results/diag
.venv/bin/mouseauth run --mode official --variant full,lstm,full_noskip --auth all --repeats 3 --stride 32 --out results/diag_official
.venv/bin/mouseauth run --mode all     --variant full_embed --auth all --repeats 3 --stride 32 --out results/fixB
.venv/bin/python scripts/collect_results.py &amp;&amp; .venv/bin/python scripts/build_report.py</pre>
<p class="note">Step-by-step walkthrough with live outputs: <code>notebooks/balabit_reproduction.ipynb</code>.</p>
</body></html>
"""

OUT.mkdir(exist_ok=True)
html_path = OUT / "reproduction_report.html"
html_path.write_text(html)
pdf_path = OUT / "reproduction_report.pdf"
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path.resolve()}", html_path.resolve().as_uri()],
               check=True, capture_output=True, timeout=120)
print("wrote", html_path, "and", pdf_path)
