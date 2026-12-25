# -*- coding: utf-8 -*-
"""Рисунки статьи в конечном размере: ширина 170 мм, Times New Roman 11 pt, 600 dpi.
Запуск из корня: python article/figures.py (нужны article/example.json и data/)."""
import os, sys, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.ticker import FuncFormatter
HERE = pathlib.Path(__file__).parent
OUT = str(HERE / 'figs'); os.makedirs(OUT, exist_ok=True); DPI = 600; MM = 1 / 25.4; FS = 11
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS,
                     'ytick.labelsize': FS, 'legend.fontsize': FS, 'mathtext.fontset': 'stix', 'axes.linewidth': 0.8})
com = lambda v, n=None: (('%g' % v) if n is None else ('%.*f' % (n, v))).replace('.', ',')
fmt = FuncFormatter(lambda v, p: com(round(v, 6)))

def fig1():
    Wm, Hm = 170.0, 82.0
    fig = plt.figure(figsize=(Wm * MM, Hm * MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, Wm); ax.set_ylim(Hm, 0); ax.axis('off')
    navy, navyf, navybg = '#2b4162', '#dce6f2', '#f4f7fb'; grn, grnf, grnbg = '#2a6b45', '#ddeee2', '#f0f8f2'; gry = '#5b6573'
    def frame(y0, y1, ec, fc):
        ax.add_patch(FancyBboxPatch((0.6, y0), Wm - 1.2, y1 - y0, boxstyle='round,pad=0,rounding_size=1.2', ec=ec, fc=fc, lw=1.0))
    def box(x, y, w, h, title, sub, ec, fc, tc, bold=False, subc=None, lw=1.1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.8', ec=ec, fc=fc, lw=lw))
        nt = title.count('\n') + 1; ns = (sub.count('\n') + 1) if sub else 0; lh = 4.25
        top = y + h / 2 - (nt + ns) * lh / 2
        ax.text(x + w / 2, top + nt * lh / 2, title, ha='center', va='center', color=tc, fontsize=FS, fontweight='bold' if bold else 'normal', linespacing=1.05)
        if sub: ax.text(x + w / 2, top + nt * lh + ns * lh / 2, sub, ha='center', va='center', color=subc or gry, fontsize=FS, linespacing=1.05)
    def arrow(x0, y0, x1, y1, c, ls='-', lw=1.1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=9))
    def line(xs, ys, c, ls='--', lw=1.0): ax.plot(xs, ys, color=c, ls=ls, lw=lw, solid_capstyle='butt')
    ws = [30.0, 30.0, 33.0, 28.0, 27.4]; gap, x0 = 3.7, 2.4; xs = [x0 + sum(ws[:k]) + k * gap for k in range(5)]; cx = [x + w / 2 for x, w in zip(xs, ws)]; bw = ws[0]
    # ---- offline contour
    frame(0.6, 39.5, '#8fa6c4', navybg)
    ax.text(2.6, 4.6, 'Офлайн-контур (выполняется однократно)', color=navy, fontsize=FS, fontweight='bold', va='center')
    y, h = 7.6, 17.5
    items = [('Отбор наборов\nданных OpenML', '161 набор,\nIR 1,5–603'), ('Расчёт\nмета-признаков', '132 признака,\n7 групп'),
             ('Разметка корпуса\nперебором', '6 стратегий,\nPR-AUC'), ('Обучение\nмета-модели', 'лес или\nбустинг'), ('Мета-модель', 'сохранена\nна диск')]
    for k, (t, s) in enumerate(items):
        box(xs[k], y, ws[k], h, t, s, navy, '#cddcec' if k == 4 else navyf, '#16243a', bold=(k == 4), lw=1.5 if k == 4 else 1.1)
        if k < 4: arrow(xs[k] + ws[k], y + h / 2, xs[k + 1], y + h / 2, navy)
    yb = y + h; A, B = 30.2, 37.3; xm = (cx[1] + cx[2]) / 2
    line([cx[1], cx[1], cx[2], cx[2]], [yb, A, A, yb], gry); line([xm, xm, cx[3], cx[3]], [A, B, B, yb + 2.2], gry); arrow(cx[3], yb + 2.4, cx[3], yb + 0.3, gry)
    ax.text(cx[1] - 1.5, yb + 2.5, 'матрица 161 × 132', ha='right', va='center', color=gry, fontsize=FS)
    ax.text((xm + cx[3]) / 2, 33.6, 'метки: лучший способ', ha='center', va='center', color=gry, fontsize=FS, linespacing=1.05)
    # ---- online contour
    frame(42.5, Hm - 0.6, '#8dbb9d', grnbg)
    ax.text(2.6, 46.3, 'Онлайн-контур (применение к новому набору данных)', color=grn, fontsize=FS, fontweight='bold', va='center')
    y2, h2 = 52.5, 14.0
    line([cx[4], cx[4], cx[3], cx[3]], [yb, 49.6, 49.6, y2 - 2.2], navy, lw=1.2); arrow(cx[3], y2 - 2.4, cx[3], y2 - 0.3, navy)
    ax.text(cx[4] - 1.5, 47.2, 'обученная модель', ha='right', va='center', color=navy, fontsize=FS)
    sk = 3.0
    ax.add_patch(Polygon([(xs[0] + sk, y2), (xs[0] + bw, y2), (xs[0] + bw - sk, y2 + h2), (xs[0], y2 + h2)], closed=True, ec=grn, fc=grnf, lw=1.1))
    ax.text(cx[0], y2 + h2 / 2, 'Новый набор\nданных', ha='center', va='center', color='#16301f', fontsize=FS, linespacing=1.05)
    it2 = [None, ('Предобработка', 'и проверка\nприменимости'), ('Расчёт\nмета-признаков', None), ('Прогноз и\nранжирование', None), ('Объяснение', 'вклады SHAP')]
    for k in range(1, 5):
        box(xs[k], y2, ws[k], h2, it2[k][0], it2[k][1], grn, grnf, '#16301f', subc='#3d6b50')
    arrow(xs[0] + bw - sk / 2, y2 + h2 / 2, xs[1], y2 + h2 / 2, grn)
    for k in range(1, 4): arrow(xs[k] + ws[k], y2 + h2 / 2, xs[k + 1], y2 + h2 / 2, grn)
    ox, ow, oy, oh = 22.0, 112.0, 69.3, 10.5
    box(ox, oy, ow, oh, 'Рекомендованный способ, вероятности всех способов,\nтекстовое объяснение выбора', None, grn, 'white', '#16301f', bold=True)
    line([cx[4], cx[4], ox + ow + 2.2], [y2 + h2, oy + oh / 2, oy + oh / 2], grn, ls='-', lw=1.1); arrow(ox + ow + 2.4, oy + oh / 2, ox + ow + 0.3, oy + oh / 2, grn)
    fig.savefig(os.path.join(OUT, 'Рисунок 1.png'), dpi=DPI); plt.close(fig)

def regret():
    import config, nested_v2 as n
    c, S, F, X = n.load(); y, R = n.labels(S, F), n.regret(S)
    P = pd.read_csv(config.DATA_DIR / 'predictions_v2.csv').set_index('did'); pred = P[n.M].idxmax(axis=1)
    return np.array([R.at[d, pred[d]] for d in c.index])

def fig2():
    r = regret(); n = len(r)
    stats = dict(n=n, mean=r.mean(), median=np.median(r), zero=int((r < 1e-12).sum()), le002=float((r <= 0.02).mean()), max=r.max())
    print('fig2 data:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()})
    Wm, Hm = 170.0, 43.0
    fig, (a, b) = plt.subplots(1, 2, figsize=(Wm * MM, Hm * MM))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.885, bottom=0.27, wspace=0.27)
    blue, red, grn = '#4878a8', '#b8343a', '#2f7d4f'
    cnt, edges, _ = a.hist(r, bins=20, range=(0, 0.2), color=blue, edgecolor='white', linewidth=0.6, zorder=2)
    print('hist counts:', cnt.astype(int).tolist()); assert cnt.sum() == n
    a.axvline(r.mean(), color=red, ls='--', lw=1.5, zorder=3, label='среднее = ' + com(r.mean(), 4))
    a.axvline(np.median(r), color=grn, ls=':', lw=2.0, zorder=3, label='медиана = ' + com(np.median(r), 4))
    a.set_xlabel('Разрыв до оптимума, PR-AUC'); a.set_ylabel('Число наборов'); a.xaxis.set_major_formatter(fmt)
    a.set_xlim(-0.008, 0.208); a.set_xticks(np.arange(0, 0.201, 0.05)); a.grid(axis='y', color='#e6e6e6', lw=0.6, zorder=0); a.legend(frameon=False, loc='upper right', handlelength=2.2)
    x = np.sort(r); yv = np.arange(1, n + 1) / n * 100
    b.step(np.r_[0, x], np.r_[0, yv], where='post', color=blue, lw=1.8, zorder=3)
    m = x <= 0.02
    b.fill_between(np.r_[0, x[m], 0.02], 0, np.r_[0, yv[m], yv[m][-1]], step='post', color='#cfe0d6', zorder=1)
    b.axvline(0.02, color=red, ls='--', lw=1.5, zorder=2)
    b.annotate(com(100 * stats['le002'], 1) + ' % наборов\nс разрывом ≤ 0,02', xy=(0.0215, yv[m][-1]), xytext=(0.075, 45), va='center',
               arrowprops=dict(arrowstyle='->', color='#444444', lw=0.9), linespacing=1.05)
    b.set_xlim(-0.004, 0.204); b.set_ylim(0, 102); b.set_yticks(range(0, 101, 20)); b.set_xticks(np.arange(0, 0.201, 0.05)); b.set_xlabel('Порог разрыва до оптимума, PR-AUC'); b.set_ylabel('Доля наборов, %')
    b.xaxis.set_major_formatter(fmt); b.grid(color='#e6e6e6', lw=0.6, zorder=0)
    for axx, lab in ((a, 'а'), (b, 'б')): axx.set_title(lab, loc='left', fontweight='bold', fontsize=FS, pad=3)
    fig.savefig(os.path.join(OUT, 'Рисунок 2.png'), dpi=DPI); plt.close(fig)

def fig3():
    # водопадная диаграмма по article/example.json: вклады SHAP модели, обученной без набора-примера
    e = json.load(open(HERE / 'example.json', encoding='utf8')); TOP = len(e['shap']['устойчивые_места'])   # по отдельности только признаки с устойчивым местом
    assert [w['признак'] for w in e['вклады'][:TOP]] == e['shap']['устойчивые_места'] and TOP >= 2
    def val(v):
        a_ = abs(v)
        if a_ == 0: return '0'
        if a_ >= 1000: return ('%.0f' % v)
        return com(float('%.3g' % v))
    rows = [(w['признак'] + ' = ' + val(w['значение']), w['shap']) for w in e['вклады'][:TOP]]
    rest = e['вклады'][TOP:]; rows.append(('остальные %d признаков' % len(rest), sum(w['shap'] for w in rest))); assert len(rest) % 10 in (0, 5, 6, 7, 8, 9) or 11 <= len(rest) % 100 <= 14
    FX, E = e['вероятность'], e['база']; assert abs(E + sum(v for _, v in rows) - FX) < 1e-9
    Wm, Hm = 170.0, 35.0
    fig = plt.figure(figsize=(Wm * MM, Hm * MM)); ax = fig.add_axes([0.275, 0.325, 0.715, 0.66])
    red, blue = '#d6336c', '#1c7ed6'; cur = FX
    for k, (lab, v) in enumerate(rows):
        x0, x1 = cur - v, cur; c = red if v > 0 else blue; lo, hi = min(x0, x1), max(x0, x1)
        ax.barh(k, hi - lo, left=lo, height=0.6, color=c, zorder=3)
        t = ('+' if v > 0 else '−') + com(abs(v), 3)
        if v > 0: ax.text(hi + 0.008, k, t, va='center', ha='left', color=c, fontsize=FS, zorder=4, bbox=dict(fc='white', ec='none', pad=0.6))
        else: ax.text(lo - 0.008, k, t, va='center', ha='right', color=c, fontsize=FS, zorder=4, bbox=dict(fc='white', ec='none', pad=0.6))
        cur = x0
    assert abs(cur - E) < 1e-9
    for xx in (E, FX): ax.axvline(xx, color='#808080', ls=':', lw=1.3, zorder=1)
    ax.text(FX - 0.01, len(rows) - 0.3, 'f(x) = ' + com(FX, 3), ha='right', va='center', color='#555555', fontsize=FS, zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    ax.text(E + 0.01, len(rows) - 0.3, 'E[f(X)] = ' + com(E, 3), ha='left', va='center', color='#555555', fontsize=FS, zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) + 0.25, -0.55)
    ax.set_xlim(0.05, 1.1); ax.set_xticks(np.arange(0.1, 1.01, 0.1)); ax.xaxis.set_major_formatter(fmt)
    ax.grid(axis='x', color='#eeeeee', lw=0.6, zorder=0)
    for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
    ax.set_xlabel('Вклад в вероятность выбора метода ' + {'smote': 'SMOTE'}[e['рекомендация']])
    fig.savefig(os.path.join(OUT, 'Рисунок 3.png'), dpi=DPI); plt.close(fig)

for f in (fig1, fig2, fig3): f()
from PIL import Image
for n in (1, 2, 3):
    p = os.path.join(OUT, 'Рисунок %d.png' % n); im = Image.open(p); im.save(p, dpi=(DPI, DPI)); print(n, im.size, round(im.size[0] / DPI * 25.4, 1), 'mm x', round(im.size[1] / DPI * 25.4, 1))
    im.resize((im.size[0] // 4, im.size[1] // 4), Image.LANCZOS).save(os.path.join(OUT, 'prev%d.png' % n))
