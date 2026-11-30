"""Build main_oral.tex: the report with each speaker's part highlighted, plus a first page with the oral plan.

Run from report/:  python make_oral.py && pdflatex main_oral && pdflatex main_oral
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
SPEAKERS = {  # key: (name, colour, slides)
    "anais": ("Ana\\\"is", "F5C400", "slides 1--3 and 18"),
    "mathis": ("Mathis", "3FAE49", "slides 4--5"),
    "antoine": ("Antoine", "2F8FE0", "slides 6--7"),
    "fleur": ("Fleur", "E0559A", "slides 8--9"),
    "rebecca": ("Rebecca", "F08A24", "slides 10--13"),
    "guilhem": ("Guilhem", "8A5CE0", "slides 14--17"),
}
# (first line of the block, line the block stops before, speaker)
BLOCKS = [
    (r"\section{Introduction and objective}", r"\subsection{Chronological split}", "anais"),
    (r"\subsection{Chronological split}", r"\section{Problem formulation}", "mathis"),
    (r"\section{Problem formulation}", r"\subsection{B3 flow", "antoine"),
    (r"\subsection{B3 flow", r"\section{Evaluation protocol}", "fleur"),
    (r"\section{Evaluation protocol}", r"\subsection{Validation stage", "rebecca"),
    (r"\subsection{Validation stage", r"\subsection{Final run}", "fleur"),
    (r"\subsection{Final run}", r"\section{Sensitivity analysis}", "rebecca"),
    (r"\section{Sensitivity analysis}", r"\section{Conclusion}", "guilhem"),
    (r"\section{Conclusion}", r"\begin{thebibliography}", "anais"),
]

PREAMBLE = r"""
\usepackage[most]{tcolorbox}
\usepackage{array}
""" + "".join(f"\\definecolor{{{k}}}{{HTML}}{{{c}}}\n" for k, (_, c, _) in SPEAKERS.items()) + r"""
% floats cannot live in a box: inside a speaker box, figures and tables are placed here
\makeatletter
\newcommand{\nofloats}{%
  \renewenvironment{figure}[1][]{\par\medskip\noindent\minipage{\linewidth}\def\@captype{figure}}{\endminipage\par\medskip}%
  \renewenvironment{table}[1][]{\par\medskip\noindent\minipage{\linewidth}\def\@captype{table}}{\endminipage\par\medskip}}
\makeatother
\newtcolorbox{speaker}[2]{enhanced jigsaw, breakable, colback=#1!22, colframe=#1, boxrule=0pt, leftrule=4pt,
  arc=0pt, left=6pt, right=6pt, top=4pt, bottom=4pt, before upper={\nofloats\setlength{\tabcolsep}{4pt}},
  title={\textbf{#2}}, fonttitle=\small\sffamily, coltitle=black, colbacktitle=#1!60,
  attach boxed title to top right={yshift=-2mm, xshift=-4mm}, boxed title style={arc=1pt, boxrule=0pt}}
"""


def tag(k):
    name, _, slides = SPEAKERS[k]
    return f"\\colorbox{{{k}!45}}{{\\strut\\textbf{{{name}}}}}"


PLAN = r"""
\newpage
\section*{Oral plan: 10 minutes, 6 speakers}
Each speaker has about 1 min 40 s. The part of the report behind each speaker's slides is highlighted in that
speaker's colour: read it to answer questions on your slides.

\medskip
\begin{center}\small
\begin{tabular}{>{\raggedright}p{2.2cm}p{2.2cm}cp{7.4cm}}
\toprule
Speaker & Slides & Time & Report sections (highlighted) \\
\midrule
""" + rf"""{tag('anais')} & 1, 2, 3 + 18 & 1:40 & \S1 Introduction, \S2.1--2.3 Data, \S10 Conclusion \\
{tag('mathis')} & 4, 5 & 1:40 & \S2.4 Chronological split, \S3 Fleet simulator \\
{tag('antoine')} & 6, 7 & 1:40 & \S4 Problem formulation, \S5.1--5.3 Baselines and DQN \\
{tag('fleur')} & 8, 9 & 1:40 & \S5.4--5.7 B3, ES, B3 ES, Kaggle; \S7.2 ES learning \\
{tag('rebecca')} & 10, 11, 12, 13 & 1:40 & \S6 Evaluation protocol, \S7.1 Run 1, \S7.3 Final run \\
{tag('guilhem')} & 14, 15, 16, 17 & 1:40 & \S8 Sensitivity, \S9 Limitations \\
""" + r"""\bottomrule
\end{tabular}
\end{center}

\subsection*{What to say on each slide}
\small
""" + rf"""
\noindent{tag('anais')}
\begin{{itemize}}\itemsep0pt
\item[1] \textit{{(0:15)}} Who we are. The question: can the New York taxi fleet waste less time empty if every idle
taxi is told where to wait? Fleet view, not driver income.
\item[2] \textit{{(0:30)}} On duty, a yellow taxi has no client 52\,\% of the time (TLC report 2025--26). About 3{{,}}000 yellow
taxis on duty. The best simple rule still loses 8.6\,\% of clients. Our only lever: an idle taxi stays or drives to one
of its 8 nearest zones, so 9 choices. Objective: fleet empty share; co-metric: share of clients served.
\item[3] \textit{{(0:30)}} Public TLC data: 199 M trips kept out of 205 M (97.2\,\%), yellow and green, 57 months, 263 zones.
Only 4 columns read (pickup/dropoff time and zone). 114 Parquet files, 3.2 GB, become 4 tables of 35 MB, the only input
of the simulator. Training on Kaggle (GPU + 4 CPU). \emph{{Hand over to Mathis.}}
\item[18] \textit{{(0:25, at the very end)}} Coordinating the fleet beats a smarter single taxi: B3 ES cuts the empty
share by 4.6 points against the best rule, serves 97\,\% of clients, wins on 28 of 28 test days, three times the DQN's
gain. Learning works best when it tunes a sound structure. Open questions: simulator vs reality, cost of driving,
drivers who refuse.
\end{{itemize}}

\noindent{tag('mathis')}
\begin{{itemize}}\itemsep0pt
\item[4] \textit{{(0:30)}} Split by time, never at random: train 2022--23 (learning, demand forecast, travel times),
validation 2024 (choose the model), test 2025--26, measured once. 150 training days for the DQN, 16 validation days,
28 test days where every policy meets the same clients.
\item[5] \textit{{(1:10)}} One full day of both fleets, minute by minute, at real size. (1) Clients appear at the real
pickups of that day, hour and zone, destinations from real flows. (2) Each is matched to the nearest idle taxi within
10 minutes of drive, lost after 10 minutes of waiting. (3) Idle taxis decide: stay, or drive to one of 8 neighbour zones.
(4) Score: fleet empty share. Taxis on duty per hour follow the TLC report. No fitted parameter: rule B2 gives 57\,\%
empty against 52\,\% in reality, so the simulator is about 5 points pessimistic and we compare policies with each
other. About 10 s per simulated day. \emph{{Hand over to Antoine.}}
\end{{itemize}}

\noindent{tag('antoine')}
\begin{{itemize}}\itemsep0pt
\item[6] \textit{{(1:00)}} Every idle taxi is an agent; one network shared by all taxis (Dueling Double DQN). State: for
the 9 candidate zones, 10 features each (expected clients, idle taxis, waiting clients, recent pickups, taxis about to
free up, drive time, lost clients, B2 pressure) + time, weekday, colour = 100 inputs. Action: one of 9 zones. Reward:
minus the empty hours until the next decision; decisions every 10 min or on arrival (semi-MDP), $\gamma = 0.8$ per hour.
Key point: on-duty time is fixed and clients are the same, so the empty share falls only by serving more clients.
Limit: the reward is per taxi, not per fleet.
\item[7] \textit{{(0:40)}} Seven policies in three families. Rules: B0 stay, B1 go to the busiest zone, B2 balance
clients per taxi (the baseline to beat). Learning per taxi: DQN, and ES on a linear score (21 settings, starts at B2).
Fleet planner: B3 sees all idle taxis at once and moves them from surplus to deficit zones (min-cost rebalancing);
B3 ES is B3 with its settings learned. \emph{{Hand over to Fleur.}}
\end{{itemize}}

\noindent{tag('fleur')}
\begin{{itemize}}\itemsep0pt
\item[8] \textit{{(0:55)}} Evolution Strategies treat the simulator as a black box and score a whole policy by the fleet
empty share, so there is no per-taxi credit problem. $\theta$ = 5 settings of B3 (horizon, drive cost, move cost,
weight of lost clients, prior weight), starting from the hand-tuned values. Each generation: 8 antithetic pairs
$\theta \pm \sigma\varepsilon$, each simulated on 4 training days, ranks, gradient, Adam step. 30 generations, 54 min
on 4 CPU cores. Learned: horizon 12 $\to$ 9 min, drive cost divided by 3, move cost by 2, so it moves more.
\item[9] \textit{{(0:45)}} Validation empty share on 8 days of 2024. DQN: best 0.543, flat after about 20 days.
ES: 0.562 $\to$ 0.549, still falling (not converged). B3 ES: 0.523 $\to$ 0.514. The final choice is made on 16 other
validation days: B3 ES is chosen. \emph{{Hand over to Rebecca.}}
\end{{itemize}}

\noindent{tag('rebecca')}
\begin{{itemize}}\itemsep0pt
\item[10] \textit{{(0:25)}} Test, 28 days of 2025--26, run once. B3 ES: 52.6\,\% empty against 57.3\,\% for B2, so
$-4.63$ points; better on 28 of 28 days; 97.0\,\% of clients served against 91.4\,\%.
\item[11] \textit{{(0:25)}} Paired difference with B2, day by day, same clients, 95\,\% bootstrap interval: B3 ES
$-4.63$ [$-5.01$, $-4.24$], B3 $-3.64$, DQN $-1.5$, ES $-1.1$, B1 $+1.7$, B0 $+6.5$. Noise of one simulated day:
0.12 point, ten times smaller than the gains.
\item[12] \textit{{(0:25)}} Validation and test rankings are identical. Both planners beat every per-taxi policy by 2 to
3.5 points, although B3 learns nothing: seeing the whole fleet matters more than learning. B3 ES beats hand-tuned B3
by 1 point on 28 of 28 days.
\item[13] \textit{{(0:25)}} Gain at every hour: about 1 point at 4h, 6--7 points from 16h to 21h, 9 points at 23h, when
demand is high and the fleet thins out. \emph{{Hand over to Guilhem.}}
\end{{itemize}}

\noindent{tag('guilhem')}
\begin{{itemize}}\itemsep0pt
\item[14] \textit{{(0:45)}} Friday 3 October 2025, 15h--21h, same clients: B2 on the left, B3 ES on the right. Each dot is
a taxi: full yellow = client on board, white ring = driving empty, pale = waiting. Background = demand. Watch B3 ES send
taxis from Manhattan to Brooklyn and JFK before the clients appear, and the counters (waiting clients, empty share).
\item[15] \textit{{(0:25)}} We changed 10 simulator assumptions (fleet and demand $\pm 20\,\%$, hourly fleet profile,
client patience, matching radius), no retraining, 12 test days. B3 ES beats B2 in 10 of 10 settings and beats B3 on
132 of 132 (setting, day) pairs. Gain larger when taxis are scarce ($-5.2$), smaller when abundant ($-3.6$), never gone.
\item[16] \textit{{(0:15)}} The price: B3 ES moves 1.15 times per taxi-hour against 0.53 for B2; empty driving is
27.8\,\% of on-duty time against 16.0\,\%. Our objective does not price driving. Client wait unchanged, 4.3 min.
\item[17] \textit{{(0:15)}} Limits: simulated city, 5 points more pessimistic than the TLC report (trust the ranking,
not the absolute savings); fuel, traffic and emissions not priced; every driver assumed to follow; ES not converged.
\emph{{Hand back to Ana\"is for the conclusion.}}
\end{{itemize}}
\normalsize
"""


def main():
    tex = (HERE / "main.tex").read_text(encoding="utf-8")
    tex = tex.replace(r"\begin{document}", PREAMBLE + r"\begin{document}", 1)
    tex = tex.replace(r"\tableofcontents", PLAN + "\n\\newpage\n\\tableofcontents", 1)
    for start, stop, k in BLOCKS:
        name, _, slides = SPEAKERS[k]
        i, j = tex.index(start), tex.index(stop)
        assert i < j, (start, stop)
        tex = tex[:i] + f"\\begin{{speaker}}{{{k}}}{{{name} -- {slides}}}\n" + tex[i:j] + "\\end{speaker}\n\n" + tex[j:]
    (HERE / "main_oral.tex").write_text(tex, encoding="utf-8")


def plain(s):
    """LaTeX of the talking points -> plain text for PowerPoint notes."""
    s = re.sub(r"\\(?:textit|emph)\{([^}]*)\}", r"\1", s)
    for a, b in [("\\,", " "), ("{,}", ","), ("--", "–"), ('\\"is', "ïs"), ("\\varepsilon", "ε"), ("\\sigma", "σ"),
                 ("\\theta", "θ"), ("\\gamma", "γ"), ("\\pm", "±"), ("\\to", "→"), ("$", ""), ("\\%", "%")]:
        s = s.replace(a, b)
    return " ".join(s.split())


def notes(pptx):
    """Write each slide's speaker, time and talking points into the deck's speaker notes."""
    from pptx import Presentation
    said = {}
    for block in re.split(r"\\noindent\\colorbox\{", PLAN)[1:]:
        name = plain(SPEAKERS[block.split("!", 1)[0]][0])
        for n, text in re.findall(r"\\item\[(\d+)\](.*?)(?=\\item\[|\\end\{itemize\})", block, re.S):
            t = plain(text)
            time, body = t[1:t.index(")")], t[t.index(")") + 1:].strip()
            said[int(n)] = f"{name} — {time}\n\n{body}"
    deck = Presentation(pptx)
    assert sorted(said) == list(range(1, len(deck.slides) + 1)), sorted(said)
    for i, slide in enumerate(deck.slides, 1):
        slide.notes_slide.notes_text_frame.text = said[i]
    deck.save(pptx)


if __name__ == "__main__":
    if sys.argv[1:2] == ["notes"]:  # python make_oral.py notes ../presentation/TAXI_ML_presentation.pptx
        notes(sys.argv[2])
    else:
        main()
