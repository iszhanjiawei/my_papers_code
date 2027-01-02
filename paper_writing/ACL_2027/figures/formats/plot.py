"""Draw CrossDub-Bench format panels from the verified aggregate CSV files."""
from pathlib import Path
import csv
import argparse

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'build' / 'format-results'
WIDTH_MM = 160
INK, GREY, GRID = '#152F44', '#486071', '#D9E3E9'
TEAL, BLUE, TINT = '#007E76', '#668DB6', '#C7D9E9'
LABELS = {'StyleDubber': 'Style\nDubber', 'Speaker2Dubber': 'Speaker2\nDubber', 'JointDub':'JointDub\n(ours)'}
SCALE = {'SPKSIM': (68, [0,20,40,60]), 'WER': (5.4, [0,1,2,3,4,5]),
         'EMOSIM': (106, [0,25,50,75,100]), 'AVSync': (60, [0,20,40,60])}
mpl.rcParams.update({
    'font.family':'sans-serif', 'font.sans-serif':['DejaVu Sans'], 'font.size':7,
    'text.color':INK, 'axes.edgecolor':GREY, 'axes.linewidth':.6, 'xtick.color':INK,
    'ytick.color':GREY, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.spines.left':False, 'legend.frameon':False, 'svg.fonttype':'none',
    'pdf.fonttype':42, 'svg.hashsalt':'CrossDub-format-eval', 'hatch.linewidth':.38,
})


def panel(fig, rows, letter, left, top, width, height, solo=False):
    fmt = rows[0]['format']
    metric = rows[0]['metric']
    assert len(rows)==3 and all(r['format']==fmt and r['metric']==metric for r in rows)
    assert rows[0]['model']=='JointDub'
    w, h = fig.get_size_inches()*72
    s = 1.52 if solo else 1
    def put(x,y,t,fs,weight='normal',color=INK,ha='left'):
        return fig.text((left+x)/w,1-(top+y*s)/h,t,ha=ha,va='center',fontsize=fs*s,
                        color=color,weight=weight)
    name = fmt if solo else f'({letter}) {fmt}'
    put(0,5.1,name,8.1,'bold')
    put(0,16.9,metric + (' (%) ↓' if metric=='WER' else ' (%) ↑'),6.7,'bold',GREY)
    put(width-1*s,16.9,f"n = {rows[0]['clips']}",6.45,color=GREY,ha='right')
    start = 14*s
    bottom = 19*s
    ax = fig.add_axes([(left+start)/w,1-(top+height-bottom)/h,(width-start-1.8*s)/w,
                       (height-bottom-25*s)/h])
    cap,ticks=SCALE[metric]
    ax.set_ylim(0,cap)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.tick_params(axis='y',length=0,labelsize=6*s,pad=2*s)
    ax.tick_params(axis='x',length=0,labelsize=5.85*s,pad=3.6*s)
    ax.set_xlim(-.42,2.43)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.46*s,color=GRID)
    ax.set_xticks([0,1,2],[LABELS.get(r['model'],r['model']) for r in rows])
    for j,(r,color) in enumerate(zip(rows,(TEAL,BLUE,TINT))):
        score,lo,hi = (float(r[k]) for k in ('score','low','high'))
        assert 0<=lo<=score<=hi<cap
        edge = (TEAL,'#4B759E','#6C8BA7')[j]
        ax.bar(j,score,width=.62,facecolor=color,edgecolor=edge,linewidth=.5*s,
               hatch=(None,None,'///')[j],zorder=2)
        ax.errorbar(j,score,yerr=[[score-lo],[hi-score]],fmt='none',ecolor=INK,
                    elinewidth=.74*s,capsize=2.45*s,capthick=.74*s,zorder=3)
        ax.annotate(f'{score:.2f}',(j,hi),xytext=(0,2.7*s),textcoords='offset points',
                    fontsize=6.8*s,ha='center',va='bottom',weight='bold' if j==0 else 'normal',
                    color=TEAL if j==0 else INK,
                    bbox=dict(facecolor='white',edgecolor='none',pad=.35*s))
        tick = ax.get_xticklabels()[j]
        tick.set_linespacing(1.1)
        if j==0:
            tick.set_weight('bold')
            tick.set_color(TEAL)
    if solo:
        put(width-1*s,5.1,rows[0]['checkpoint'],6.2,color=GREY,ha='right')
    return ax


def export(fig, base):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax in fig.axes:
        labels = [t.get_window_extent(renderer) for t in ax.get_xticklabels()]
        assert all(a.x1 < b.x0 for a,b in zip(labels,labels[1:])), (base, labels)
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text() and t.get_transform() is not None:
            b = t.get_window_extent(renderer)
            assert b.x0 >= -1 and b.x1 <= fig.bbox.width+1 and b.y0 >= -1 and b.y1 <= fig.bbox.height+1, (base,t,b)
    fig.savefig(base.with_suffix('.pdf'),metadata={'CreationDate':None,'Title':base.name})
    fig.savefig(base.with_suffix('.svg'),metadata={'Date':None})
    fig.savefig(base.with_suffix('.png'),dpi=400)
    if base.name == "CrossDub-Formats":
        fig.savefig(base.with_suffix('.tiff'),dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(fig)


def render(out,variant):
    with (out/'panels.csv').open() as f:
        data = [r for r in csv.DictReader(f) if r['variant']==variant]
    assert len(data)==24
    groups=[data[j:j+3] for j in range(0,len(data),3)]
    assert len({r[0]['format'] for r in groups})==8
    d=out/variant
    d.mkdir(parents=True,exist_ok=True)
    w=WIDTH_MM*72/25.4
    gap=7
    cell=(w-3*gap-3)/4
    # Extra axis height balances the two text columns above the full-width figure.
    high=143
    h=high*2+10
    fig=plt.figure(figsize=(w/72,h/72),dpi=400,facecolor='white')
    for i,group in enumerate(groups):
        letter=chr(97+i)
        panel(fig,group,letter,1.3+(i%4)*(cell+gap),1+(i//4)*(high+7),cell,high)
        sw, sh = 200, 187
        solo=plt.figure(figsize=(sw/72,sh/72),dpi=400,facecolor='white')
        panel(solo,group,letter,3,2,sw-6,sh-5,solo=True)
        export(solo,d/(letter+'-'+group[0]['format']))
    export(fig,d/'CrossDub-Formats')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    for variant in ['joint500','joint1000']:
        render(args.out,variant)
