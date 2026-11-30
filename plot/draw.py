"""Western Pacific figure proofs, using the audited notification series."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

OUT = Path(__file__).resolve().parent
SRC = OUT / "source"
sys.path.insert(0, str(SRC))
from check import model_design
from monthly import fit, harmonics

NAMES = dict(zip(
    ['Scarlet fever', 'Pertussis', 'Pulmonary tuberculosis', 'Measles', 'Hepatitis A', 'Hepatitis E', 'Dysentery', 'Typhoid and paratyphoid', 'Malaria', 'Haemorrhagic fever with renal syndrome', 'Brucellosis', 'Hepatitis B', 'Hepatitis C', 'Syphilis', 'Gonorrhoea', 'AIDS', 'Unclassified hepatitis'],
    ['Scarlet fever','Pertussis','Pulmonary tuberculosis','Measles','Hepatitis A','Hepatitis E',
     'Dysentery','Typhoid and paratyphoid','Malaria','Haemorrhagic fever with renal syndrome',
     'Brucellosis','Hepatitis B','Hepatitis C','Syphilis','Gonorrhoea','AIDS','Unclassified hepatitis'], strict=True))
GROUPS = [('Respiratory',4),('Enteric',4),('Zoonotic or vector-borne',3),
          ('Bloodborne or sexually transmitted',5),('Unclassified',1)]
INK, MUTED, GRID = '#16263a', '#4b6071', '#dfe7ec'
TEAL, ORANGE, GREY = '#00766e', '#ae4c20', '#83919b'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':INK,
    'axes.labelcolor':INK,'xtick.color':MUTED,'ytick.color':INK,'axes.edgecolor':GRID,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
data = pd.read_csv(SRC/'national_input_population.csv',parse_dates=['date'])
assert not data.duplicated(['date','disease']).any()
assert data.cases.notna().all() and data.groupby(['disease','year']).month.nunique().eq(12).all()
assert set(data.disease) == set(NAMES)


def save(fig, name):
    for extension in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{extension}', dpi=300, facecolor='white')
    plt.close(fig)


def header(fig, title):
    fig.text(.06,.949,title,fontsize=15,weight='bold',ha='left')


def clean(ax):
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def mult(x, _):
    return f'{x:g}×'


def group_labels(fig, axis, x):
    start = 0
    for label, (_, size) in zip(['Respiratory','Enteric','Zoonotic /\nvector-borne','Bloodborne /\nSTI','Unclassified'], GROUPS):
        center = start + (size - 1) / 2
        y = fig.transFigure.inverted().transform(axis.transData.transform((1, center)))[1]
        fig.text(x, y, label, va='center', color=MUTED, fontsize=7.5, weight='bold')
        start += size


def landscape():
    counts = data.groupby(['disease','year']).cases.sum().unstack().reindex(list(NAMES))
    baseline = counts.loc[:,2017:2019].mean(axis=1)
    index = counts.div(baseline,axis=0)
    assert index.gt(0).all().all()
    fig = plt.figure(figsize=(10.4,7))
    header(fig,'National notifications across 17 diseases, 2010–23')
    fig.text(.06,.900,'Annual counts relative to each disease’s 2017–19 mean',color=MUTED,fontsize=10)
    ax = fig.add_axes([.33,.20,.50,.63])
    note = fig.add_axes([.845,.20,.11,.63],sharey=ax)
    ramp = LinearSegmentedColormap.from_list('div',['#086a81','#edf6f6','#faf9f7','#fbeee2','#a34224'])
    cmap = ax.imshow(np.log2(index).to_numpy(),cmap=ramp,
                     norm=TwoSlopeNorm(vmin=-2,vcenter=0,vmax=2),aspect='auto')
    ax.set_xticks(range(14),counts.columns,rotation=35,fontsize=8)
    ax.set_yticks(range(17),[n.replace('Haemorrhagic fever with renal syndrome','Haemorrhagic fever with\nrenal syndrome') for n in NAMES.values()],fontsize=8.1)
    ax.tick_params(axis='y',pad=8)
    clean(ax)
    ax.spines[:].set_visible(False)
    for x in range(1,14):
        ax.axvline(x-.5,color='white',lw=.7)
    for y in range(1,17):
        ax.axhline(y-.5,color='white',lw=.7)
    cut = 0
    for _, length in GROUPS:
        ax.axhline(cut-.5,color=INK if cut else 'white',lw=.7 if cut else 1.1)
        cut += length
    ax.axvline(9.5,color=INK,lw=1.1)
    ax.axvline(12.5,color=INK,lw=1.1)
    ax.text(11,1.018,'Pandemic period',transform=ax.get_xaxis_transform(),ha='center',fontsize=8,weight='bold')
    note.text(.96,1.018,'2023 cases',transform=note.transAxes,ha='right',fontsize=8,weight='bold')
    note.set_xlim(0,1)
    for y,value in enumerate(counts[2023]):
        note.text(.96,y,f'{value:,}',ha='right',va='center',fontsize=8.5)
    note.axis('off')
    cb = fig.colorbar(cmap,cax=fig.add_axes([.33,.115,.36,.018]),orientation='horizontal',
                      ticks=[-2,-1,0,1,2],extend='both')
    cb.ax.set_xticklabels(['0.25×','0.5×','1×','2×','4×'])
    cb.ax.tick_params(length=0,labelsize=8)
    cb.outline.set_visible(False)
    fig.text(.06,.038,'STI = sexually transmitted infection. Colours saturate beyond 0.25× and 4×.',fontsize=8,color=MUTED)
    group_labels(fig,ax,.025)
    save(fig,'Figure_1_notification_trends')
    counts.to_csv(OUT/'figure1_annual_counts.csv')


def seasonality():
    env = pd.read_csv(SRC/'national_environment_2010_2023.csv',parse_dates=['date'])
    date,x = model_design(env,2020,3,'common_slopes')
    offset = date.date.dt.days_in_month.to_numpy()/(365.25/12)
    months = np.arange(1,13)
    basis = harmonics(months)
    summaries = pd.read_csv(SRC/'seasonal_window_results.csv')
    take = summaries.query("pre_years==3 and spec=='common_slopes' and hac==6 and break_year in [2017,2020]")
    fig = plt.figure(figsize=(11,12))
    fig.text(.07,.973,'National seasonal profiles across 17 notifiable outcomes',fontsize=16,weight='bold')
    layout=fig.add_gridspec(5,4,left=.07,right=.98,bottom=.055,top=.917,hspace=.82,wspace=.31)
    amps=pd.read_csv(OUT.parent/'Appendix/Table_S15_amplitudes.csv').query("break_year==2020 and pre_years==3 and spec=='common_slopes' and hac==6").set_index('disease')
    rows=[]
    axes=[]
    q=pd.read_csv(OUT.parent/'Appendix/Table_S1_all_17_shape_tests.csv').query("break_year==2020 and hac==6 and spec=='common_slopes'").set_index('disease').q_17_within_window
    for i,(k,english) in enumerate(NAMES.items()):
        ax=fig.add_subplot(layout[i//4,i%4])
        axes.append(ax)
        outcome=data.loc[data.disease.eq(k)].set_index('date').loc[date.date].cases
        beta,_=fit(outcome.to_numpy(),x,offset)
        obs=data.loc[data.disease.eq(k)&data.date.dt.year.eq(2023)].sort_values('date')
        daily=obs.cases.to_numpy()/obs.date.dt.days_in_month.to_numpy()
        profiles=[np.exp(basis@beta[:4]),np.exp(basis@beta[4:8]),daily/np.exp(np.log(daily).mean())]
        for n,(label,relative) in enumerate(zip(['2017–19','2020–22','Observed, 2023'],profiles)):
            assert len(relative)==12 and np.isclose(np.log(relative).mean(),0)
            if n<2:
                ax.plot(months,relative,color=[TEAL,ORANGE][n],ls=['-','--'][n],lw=1.8,label=label)
            else:
                ax.scatter(months,relative,s=11,facecolors='none',edgecolors=GREY,lw=1.15,label=label)
            rows.extend(dict(disease=english,period=label,month=m,seasonal_multiplier=v) for m,v in zip(months,relative))
        title=english.replace('Haemorrhagic fever with renal syndrome','HFRS')
        r=amps.loc[k]
        ax.text(0,1.02,f'{r.peak_trough_ratio_post_vs_pre:.2f} ({r.projected_lower:.2f}–{r.projected_upper:.2f})',transform=ax.transAxes,fontsize=8)
        ax.set_title(title+(' *' if q[k]<.05 else ''),pad=14,fontsize=10,loc='left',weight='bold',color=TEAL if q[k]<.05 else INK)
        ax.set_xticks([1,4,7,10,12],['Jan','Apr','Jul','Oct','Dec'],fontsize=8)
        ax.axhline(1,color=GRID,lw=.8,zorder=0)
        clean(ax)
    vals=pd.DataFrame(rows).seasonal_multiplier
    for ax in axes:
        ax.set_yscale('log')
        ax.set_ylim(vals.min()*.92,vals.max()*1.08)
        ax.set_yticks([.25,1,4],['0.25','1','4'],fontsize=8)
        ax.yaxis.set_minor_locator(NullLocator())
    key=fig.add_subplot(layout[4,1:])
    key.axis('off')
    key.legend(*axes[0].get_legend_handles_labels(),loc='upper left',ncol=3,frameon=False)
    key.text(.02,.52,'Monthly rate relative to the annual geometric mean (log scale).',fontsize=9)
    key.text(.02,.28,'* Seasonal shape differs between periods (adjusted p < 0.05).',fontsize=9,color=TEAL)
    key.text(.02,.04,'Panel estimates compare peak-to-trough ratios (projected 95% CI).',fontsize=9)
    save(fig,'Figure_2_seasonal_profiles')
    pd.DataFrame(rows).to_csv(OUT/'figure2_fitted_values.csv',index=False)
    amps.to_csv(OUT/'figure2_peak_to_trough.csv')


def resources():
    source=SRC
    fields=['temperature_c','rh_proxy_pct','pm25']
    effects=pd.read_csv(source/'interactions.csv').query(
        "resource=='physicians_per_10k' and prior_year and province_trends").copy()
    checks=pd.read_csv(SRC/'component_estimates.csv')
    checks=checks.loc[checks.exposure.eq('pm25') & checks.province_trends & checks.prior_year]
    fig=plt.figure(figsize=(10.4,7.6))
    header(fig,'Physician density and environmental associations')
    fig.text(.06,.903,'17 diseases and Panels A–C: 2017–23 · 205 province-years · Previous-year physician density · Global q < 0.001',color=MUTED,fontsize=10)
    layout=fig.add_gridspec(2,3,left=.34,right=.94,bottom=.14,top=.83,hspace=.48,wspace=.28,height_ratios=[4,1.6])
    rows=np.arange(17)
    for j,(field,label) in enumerate(zip(fields,['Temperature','Relative humidity',r'$\mathrm{PM}_{2.5}$'],strict=True)):
        ax=fig.add_subplot(layout[0,j])
        frame=effects.loc[effects.exposure.eq(field)].set_index('disease').reindex(list(NAMES))
        for y,(value,lo,hi,q) in enumerate(frame[['ratio_of_rate_ratios','lower_95','upper_95','q_across_resources']].itertuples(index=False,name=None)):
            colour=TEAL if q<.05 else GREY
            ax.hlines(y,lo,hi,color=colour,lw=1.1)
            ax.scatter(value,y,color=colour,s=17 if q<.05 else 12,zorder=3)
        ax.set_xscale('log')
        ax.set_xlim(.19,3.35)
        ax.set_ylim(16.6,-.6)
        ax.set_xticks([.25,.5,1,2,3],['0.25','0.5','1','2','3'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(rows,[n.replace('Haemorrhagic fever with renal syndrome','HFRS') for n in NAMES.values()] if j==0 else ['']*len(rows),fontsize=7.7)
        ax.axvline(1,color=GREY,ls=':',lw=1)
        for split in [3.5,7.5,10.5,15.5]:
            ax.axhline(split,color='#a7b8c4',lw=.9)
        ax.set_title(f'{chr(65+j)}   {label}',loc='left',weight='bold',pad=9)
        clean(ax)
        if j==0: group_labels(fig,ax,.025)
        if j==1:
            ax.set_xlabel('Ratio of rate ratios')
    ax=fig.add_subplot(layout[1,:])
    ax.set_title(r'D   Scarlet fever and $\mathrm{PM}_{2.5}$',loc='left',weight='bold',pad=8)
    weak=checks.loc[checks.specification.eq('decomposed, province and year-specific PM slopes')
                    & checks.component.eq('within')].iloc[0]
    direct=effects.loc[effects.disease.eq('Scarlet fever')&effects.exposure.eq('pm25')].iloc[0]
    assert len(effects)==51 and abs(direct.high-direct.low-6.57)<.01
    gtest = pd.read_csv(SRC/'global_tests.csv').query(
        "resource=='physicians_per_10k' and prior_year and province_trends").iloc[0]
    assert gtest.q_resource_global<.001
    extended=pd.read_csv(OUT.parent/'Appendix/Table_S14_resource_window_individual.csv').query(
        "resource=='physicians_per_10k' and prior_year and province_trends and disease=='Scarlet fever' and exposure=='pm25'").squeeze()
    rr=[(direct.ratio_of_rate_ratios,direct.lower_95,direct.upper_95),(weak.ratio,weak.lower_95,weak.upper_95),(extended.ratio_of_rate_ratios,extended.lower_95,extended.upper_95)]
    for y,(value,lo,hi) in enumerate(rr):
        colour=TEAL if y==0 else GREY
        ax.hlines(y,lo,hi,color=colour,lw=2)
        ax.scatter(value,y,color=colour,s=25,zorder=3)
        ax.text(3.5,y,f'{value:.2f}  ({lo:.2f}–{hi:.2f})',va='center',fontsize=8)
    ax.set_xscale('log')
    ax.set_xlim(.17,6.6)
    ax.set_xticks([.25,.5,1,2,4],['0.25','0.5','1','2','4'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(2.6,-.6)
    ax.set_yticks([0,1,2],['Pooled (2017–23)','Within province, varying slopes (2017–23)','Extended window (2011–23)'],fontsize=8)
    ax.axvline(1,color=GREY,ls=':',lw=1)
    clean(ax)
    fig.text(.06,.061,'Points and lines show estimates and pointwise 95% CIs. Teal in A–C denotes q < 0.05 across all 204 interactions.',
             fontsize=7.8,color=MUTED)
    fig.text(.06,.036,'Panel D uses the same contrast of 6.57 physicians per 10,000 residents. HFRS = haemorrhagic fever with renal syndrome.',
             fontsize=7.8,color=MUTED)
    effects.to_csv(OUT/'figure3_physician_density.csv',index=False)
    pd.DataFrame(rr, columns=['rr_ratio','lower_95','upper_95'],
                 index=['Pooled 2017–23','Within-province varying slopes 2017–23','Extended window 2011–23']).to_csv(OUT/'figure3_scarlet_fever_check.csv')
    save(fig,'Figure_3_physician_density')


if __name__=='__main__':
    landscape()
    seasonality()
    resources()
