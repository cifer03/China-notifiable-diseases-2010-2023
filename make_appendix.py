from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape,A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from PIL import Image as PILImage

root=Path(__file__).resolve().parent
a=root/'Appendix'
province=dict(zip([11,12,13,14,15,21,22,23,31,32,33,34,35,36,37,41,42,43,44,45,46,50,51,52,53,54,61,62,63,64,65],
 'Beijing Tianjin Hebei Shanxi Inner_Mongolia Liaoning Jilin Heilongjiang Shanghai Jiangsu Zhejiang Anhui Fujian Jiangxi Shandong Henan Hubei Hunan Guangdong Guangxi Hainan Chongqing Sichuan Guizhou Yunnan Xizang Shaanxi Gansu Qinghai Ningxia Xinjiang'.replace('_','~').split(),strict=True))
province={k:v.replace('~',' ') for k,v in province.items()}
names=dict(zip(['Scarlet fever', 'Pertussis', 'Pulmonary tuberculosis', 'Measles', 'Hepatitis A', 'Hepatitis E', 'Dysentery', 'Typhoid and paratyphoid', 'Malaria', 'Haemorrhagic fever with renal syndrome', 'Brucellosis', 'Hepatitis B', 'Hepatitis C', 'Syphilis', 'Gonorrhoea', 'AIDS', 'Unclassified hepatitis'],
['Scarlet fever','Pertussis','Pulmonary tuberculosis','Measles','Hepatitis A','Hepatitis E','Dysentery','Typhoid and paratyphoid','Malaria','Haemorrhagic fever with renal syndrome','Brucellosis','Hepatitis B','Hepatitis C','Syphilis','Gonorrhoea','AIDS','Unclassified hepatitis'],strict=True))
resources={'physicians_per_10k':'Physician density','nurses_per_10k':'Nurse density','beds_per_10k':'Bed density','visits_per_resident':'Visits per resident'}
exposure={'temperature_c':'Temperature','rh_proxy_pct':'Relative humidity','pm25':'PM2.5'}
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':'#172c40'})
def save(fig,file):
    for ext in ('pdf','png'):
        fig.savefig(a/f'{file}.{ext}',dpi=300,facecolor='white')
    plt.close(fig)
def draw_coverage():
    d=pd.read_csv(a/'Figure_S1_coverage_values.csv')
    years=list(range(2011,2024))
    b=d.pivot(index='province_code',columns='year',values='original_yearbook').astype(int)
    c=d.pivot(index='province_code',columns='year',values='including_2014_candidate').astype(int)
    assert b.values.sum()==337 and c.values.sum()==364 and (b<=c).all().all()
    idx=pd.DataFrame({'orig':b.sum(1),'candidate':c.sum(1)}).sort_values(['orig','candidate'],ascending=False,kind='stable').index
    b,c=b.loc[idx,years],c.loc[idx,years]
    fig,ax=plt.subplots(figsize=(10.8,8.3));fig.subplots_adjust(left=.18,right=.72,top=.86,bottom=.16)
    ax.imshow(b+c,cmap=ListedColormap(['#edf0f3','#d8a761','#146a75']),aspect='auto',vmin=0,vmax=2)
    ax.set_xticks(range(13),[str(y) for y in years],rotation=45,ha='right',fontsize=8)
    ax.set_yticks(range(31),[province[k//10000] for k in idx],fontsize=7.6)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5,13,1),minor=True);ax.set_yticks(np.arange(-.5,31,1),minor=True)
    ax.grid(which='minor',color='white',lw=.58);ax.tick_params(which='minor',length=0)
    for sp in ax.spines.values():sp.set_visible(False)
    totals = fig.add_axes([.73,.16,.20,.70], sharey=ax)
    totals.set_xlim(0, 1)
    totals.axis('off')
    totals.text(.5, 1.045, 'Included years (n/13)', transform=totals.transAxes,
                fontsize=8, ha='center', va='bottom')
    for x, title, counts in [(.23, 'Original', b), (.73, 'Candidate', c)]:
        totals.text(x, 1.007, title, transform=totals.transAxes,
                    fontsize=7.5, ha='center', va='bottom')
        for i, k in enumerate(idx):
            totals.text(x, i, str(counts.loc[k].sum()), va='center', ha='center', fontsize=7.5)
    for y, v, label in [(-.101,b,'Original'),(-.145,c,'Candidate')]:
        ax.text(-.75,y,label,ha='right',va='center',fontsize=8,transform=ax.get_xaxis_transform())
        for j,n in enumerate(v.sum()):
            ax.text(j,y,str(n),ha='center',va='center',fontsize=7.5,transform=ax.get_xaxis_transform())
        ax.text(13,y,f'{v.values.sum()} total',va='center',fontsize=8,transform=ax.get_xaxis_transform())
    fig.text(.18,.958,'Annual provincial panel coverage',weight='bold',fontsize=16)
    fig.text(.18,.924,'Included provinces by year (n/31) are shown below the matrix.',fontsize=9)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color='#146a75',label='Original'),Patch(color='#d8a761',label='Candidate only'),Patch(color='#edf0f3',label='Missing')],
               loc='upper left',bbox_to_anchor=(.17,.916),ncol=3,frameon=False,fontsize=8)
    save(fig,'Figure_S1_annual_panel_coverage')

def draw_declines():
    d=pd.read_csv(a/'Figure_S2_map_values.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,8.3))
    fig.subplots_adjust(left=.17,right=.95,top=.86,bottom=.12,wspace=.62)
    for ax,(key,colour) in zip(axes,[('Measles','#1b6b93'),('Dysentery','#427849')],strict=True):
        z=d.loc[d.disease.eq(key)].sort_values('decline_per_100k')
        assert len(z)==31 and z.decline_per_100k.gt(0).all()
        y=np.arange(len(z)); v=z.decline_per_100k.to_numpy()
        ax.hlines(y,0,v,color='#dce5eb',lw=1.1)
        ax.scatter(v[:-3],y[:-3],s=14,color=colour)
        ax.scatter(v[-3:],y[-3:],s=25,color=colour)
        for val,yi in zip(v[-3:],y[-3:],strict=True):
            ax.annotate(f'{val:.2f}',(val,yi),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
        ax.set_xlim(0,v.max()*1.26)
        ax.set_yticks(y,[province[k//10000] for k in z.province_code],fontsize=7.3)
        ax.set_title(names[key],loc='left',weight='bold',fontsize=12)
        ax.set_xlabel('Fewer notifications per 100,000',fontsize=8)
        ax.tick_params(length=0)
        ax.spines[['right','top','left']].set_visible(False)
    fig.text(.06,.954,'Changes in mean annual notification rates by province',fontsize=15,weight='bold')
    fig.text(.06,.919,'2017–19 compared with 2020–22. Scales differ by outcome.',fontsize=9)
    save(fig,'Figure_S2_provincial_declines_ranked')

draw_coverage()
draw_declines()
pdfmetrics.registerFont(TTFont('AppendixSans',matplotlib.font_manager.findfont('DejaVu Sans')))
pdfmetrics.registerFont(TTFont('AppendixBold',matplotlib.font_manager.findfont(
    matplotlib.font_manager.FontProperties(family='DejaVu Sans', weight='bold'))))
sty=getSampleStyleSheet()
sty['Normal'].fontName='AppendixSans'
sty['Heading1'].fontName='AppendixBold'
sty['Title'].fontName='AppendixBold'
sty.add(ParagraphStyle(name='Cell',fontName='AppendixSans',fontSize=8,leading=10))
sty['Normal'].spaceAfter=8
sty['Title'].textColor=colors.HexColor('#173248')
story=[]
def phrase(x,style='Normal'):
    return Paragraph(x,sty[style])
def heading(x,note=None):
    story.extend([phrase(x,'Heading1')])
    if note: story.append(phrase(note))
def table(cols, rows, widths):
    t=Table([[phrase(str(x),'Cell') for x in cols]]+[[phrase(str(x),'Cell') for x in row] for row in rows],
            colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e2eef3')),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f3f6f7')]),
    ('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8ca3b1')),
    ('TOPPADDING',(0,0),(-1,-1),2 if cols[0]=='Contents' else 5),('BOTTOMPADDING',(0,0),(-1,-1),3 if cols[0]=='Contents' else 5)]))
    story.append(t)
def figure(name):
    f=a/(name+'.png')
    w,h=PILImage.open(f).size
    scale=min(690/w,435/h)
    story.append(Image(str(f),width=w*scale,height=h*scale))
def pp(x):
    return '&lt;0.001' if x<.001 else f'{x:.3f}'
def fmt(x,l,u):
    return f'{x:.2f} ({l:.2f} to {u:.2f})'
story.append(phrase('Supplementary appendix','Title'))
story.append(phrase('National trends, seasonality, and provincial variation in notifications of 17 infectious diseases in mainland China, 2010–23: an ecological study'))
sections=[
 ('Figure S1. Annual provincial panel coverage','2'),
 ('Figure S2. Provincial changes in measles and dysentery reporting','3'),
 ('Table S1. Seasonal shape tests across 17 outcomes','4'),
 ('Table S2. Resource interaction estimates','5–16'),
 ('Table S3. Joint resource tests','17'),
 ('Table S4. Cross-product temperature rank agreement','18'),
 ('Table S5. Transmission-group temperature contrasts','19'),
 ('Table S6. Annual association models','20–22'), ('Table S7. Global tests across diseases','23'),
 ('Table S8. Scarlet fever and physician density','24–26'),
 ('Table S9. July 2020 national notification corrections','27'),
 ('Table S10. Annual national notifications','28–29'),
 ('Table S11. Fitted national seasonal profiles','30'),
 ('Table S12. Province-year population weights','31'), ('Table S13. Physician-density interaction by period','32'), ('Table S14. Resource interactions over 2011–23','33'),('Table S15. Seasonal amplitude across 17 outcomes','34'),('Table S16. Provincial changes across 17 outcomes','35'),('Table S17. Changes in calendar-quarter shares across 17 outcomes','36–37')]
table(['Contents','Page'],sections,[625,65])
story.append(Spacer(1,12))
story.append(phrase('This PDF presents the selected specifications identified in each table note. The accompanying machine-readable tables retain full precision and the remaining specifications.'))
story.append(PageBreak())
heading(sections[0][0],'The original and sensitivity samples include 337 and 364 of 403 possible province-years, respectively. Candidate cells depend on the candidate 2014 hepatitis C series.')
figure('Figure_S1_annual_panel_coverage');story.append(PageBreak())
heading(sections[1][0],'The difference is the mean annual rate in 2017–19 minus the mean in 2020–22. Both disease series cover all 31 mainland study jurisdictions. The three largest decreases are labelled in each panel.')
figure('Figure_S2_provincial_declines_ranked');story.append(PageBreak())
heading(sections[2][0],'Adjusted p values for the joint test of four harmonic coefficients. This table shows the common-slope specification, six-month HAC bandwidth and five equal-length splits. Adjustment covers 17 outcomes within each split. The CSV includes the other exposure specifications and bandwidths.')
s=pd.read_csv(a/'Table_S1_all_17_shape_tests.csv').query("hac==6 and spec=='common_slopes'").pivot(index='disease',columns='break_year',values='q_17_within_window')
s=s.reindex(names)
table(['Disease',*map(str,s.columns)],[[names[k],*(pp(v) for v in row)] for k,row in s.iterrows()],[223,93,93,93,93,93])
story.append(PageBreak())
s=pd.read_csv(a/'Table_S2_resource_interactions.csv').query('province_trends')
for resource,label in resources.items():
    heading(sections[3][0]+f' for {label.lower()}', 'Models include province-specific trends. Values are ratios of rate ratios with pointwise 95% CIs. Adjusted p values cover 204 comparisons within each timing and trend specification.')
    sub=s[s.resource.eq(resource)].set_index(['disease','exposure','prior_year'])
    for j,(key,exp) in enumerate(exposure.items()):
        if j==2:
            story.append(PageBreak())
            heading(sections[3][0]+f' for {label.lower()} continued')
        rows=[]
        for k, name in names.items():
            vals=[]
            for prior in (False,True):
                r=sub.loc[(k,key,prior)]
                vals.extend([fmt(r.ratio_of_rate_ratios,r.lower_95,r.upper_95),pp(r.q_across_resources)])
            rows.append([name,*vals])
        table([exp,'Current (95% CI)','Adj p','Previous year (95% CI)','Adj p'],rows,[220,140,67,170,70])
        story.append(Spacer(1,8))
        if j==0:
            story.append(PageBreak())
            heading(sections[3][0]+f' for {label.lower()} continued')
    story.append(PageBreak())
heading(sections[4][0],'Reported p values are adjusted across four resource measures within each timing and trend specification.')
s=pd.read_csv(a/'Table_S3_global_resource_tests.csv')
table(['Resource','Exposure timing','Province trends','Adjusted p'],
[[resources[r.resource],'Previous year' if r.prior_year else 'Current','Yes' if r.province_trends else 'No',pp(r.q_resource_global)] for r in s.itertuples()],[193,150,150,150])
story.append(PageBreak())
heading(sections[5][0],'Spearman correlation of the ranks of 17 disease-specific temperature point estimates. The common valid footprint includes the years through 2023. Results are displayed for fitted samples with and without 2023.')
s=pd.read_csv(a/'Table_S4_temperature_product_rankings.csv').query('footprint_end==2023')
table(['Model','Through','Comparison','Spearman','Common top five','Sign changes'],
[[r.model,r.last_year,r.comparison.replace('_',' '),f'{r.spearman:.3f}',r.top5_overlap,r.sign_flips] for r in s.itertuples()],[73,70,234,84,115,100])
story.append(PageBreak())
s=pd.read_csv(a/'Table_S5_temperature_group_contrasts.csv').query("footprint_end==2023 and last_year==2023")
heading(sections[6][0],'These rows use M1 and M2 on the full common sample. Values are ratios of rate ratios with simultaneous intervals. The accompanying CSV includes 2011–22 results.')
def group(k):
    return {'Bloodborne or sexually transmitted':'Bloodborne or sexual','Zoonotic or vector-borne':'Zoonotic or vector-borne'}.get(k,k)
for model,frame in s.groupby('model',sort=True):
    ss=frame.set_index(['first','second','specification'])
    rows=[[group(k)+' vs '+group(l),*[fmt(*(ss.loc[(k,l,v)][['rr_ratio','simultaneous_lower','simultaneous_upper']])) for v in ('era5_area','era5_pop','chm_area','chm_pop')]] for k,l in frame[['first','second']].drop_duplicates().itertuples(index=False,name=None)]
    table([model+' group contrast','ERA5 area','ERA5 population','CHM area','CHM population'],rows,[231,109,109,109,109]);story.append(Spacer(1,8))
story.append(PageBreak())
s=pd.read_csv(a/'Table_S6_annual_model_estimates.csv').query("sample=='original_yearbook'").set_index(['disease','exposure','model','contrast'])
for pos,(key,exp) in enumerate(exposure.items()):
    heading(sections[7][0]+f' for {exp}','M1, M2 and M4 are rate ratios. M3 is a coefficient on log(1 + rate). M4 shows the summed lag-zero and lag-one association. Intervals are pointwise 95% CIs.')
    rows=[]
    for k,name in names.items():
        vals=[]
        for model,contrast in [('M1_PPML','current'),('M2_PPML_province_trends','current'),('M3_log1p_OLS','current'),('M4_lagged_PPML','current_plus_lag1')]:
            r=s.loc[(k,key,model,contrast)]
            ar=r[['beta','lower_95','upper_95']].to_numpy(dtype=float)
            vals.append(fmt(*(ar if model.startswith('M3') else np.exp(ar))))
        rows.append([name,*vals])
    table(['Disease','M1','M2','M3','M4'],rows,[190,120,120,120,120])
    if pos<2: story.append(PageBreak())
story.append(PageBreak())
d=pd.read_csv(a/'Table_S7_annual_global_tests.csv')
heading(sections[8][0],'Each cell reports nominal / adjusted p for differences across 17 diseases. Adjustment spans the three exposures within sample, model and contrast. M4 distinguishes current, previous-year and summed coefficients.')
rows=[]
for (sample,model,contrast),g in d.groupby(['sample','model','contrast'],sort=False):
    sample_label={'original_yearbook':'Original','including_2014_candidate':'2014 candidate','2017–2023_expanded_resources':'2017–23 resources'}[sample]
    rows.append([sample_label,str(g.n.iloc[0]),model.split('_')[0],{'current':'Current','lag1':'Previous year','current_plus_lag1':'Sum'}[contrast],*[pp(g.set_index('exposure').loc[k,'p'])+' / '+pp(g.set_index('exposure').loc[k,'q']) for k in exposure]])
table(['Sample','Province-years','Model','Contrast','Temperature','Humidity','PM2.5'],rows,[100,84,50,85,110,110,110])
story.append(PageBreak())
d=pd.read_csv(a/'Table_S8_scarlet_fever_decomposition.csv')
for k,v in exposure.items():
    heading(sections[9][0]+' — '+v,'All models use 205 province-years. Entries are ratios of rate ratios with pointwise 95% intervals. Columns distinguish physician-density timing and adjustment for province-specific trends. Within/between is the ratio of those interaction estimates.')
    rows=[]
    for (spec,comp),g in d[d.exposure==k].groupby(['specification','component'],sort=False):
        r=g.set_index(['prior_year','province_trends'])
        rows.append([spec,comp.replace('within relative to between','within/between'),*[fmt(*r.loc[(prior,tr),['ratio','lower_95','upper_95']]) for prior,tr in [(False,False),(False,True),(True,False),(True,True)]]])
    table(['Model','Component','Current','Current + trends','Previous year','Previous + trends'],rows,[178,100,106,106,106,106])
    story.append(PageBreak())
d=pd.read_csv(a/'Table_S9_july_2020_correction.csv').set_index('disease')
heading(sections[10][0],'The original July input duplicated the August vector. Corrected counts come from the July bulletin (China CDC Weekly, doi:10.46234/ccdcw2020.190).')
table(['Outcome','Original July input','Corrected July count'],[[v,f"{d.loc[k,'cases']:,}",f"{d.loc[k,'corrected_cases']:,}"] for k,v in names.items()],[265,180,180])
story.append(PageBreak())
d=pd.read_csv(a/'Table_S10_national_notification_counts.csv').set_index('disease')
for years in [range(2010,2017),range(2017,2024)]:
    heading(sections[11][0]+f', {years[0]}–{years[-1]}','Annual counts are sums of the corrected monthly notifications, before final annual verification.')
    table(['Outcome',*map(str,years)],[[v,*[f"{d.loc[k,str(y)]:,}" for y in years]] for k,v in names.items()],[225]+[73]*7)
    story.append(PageBreak())
d=pd.read_csv(a/'Table_S11_fitted_seasonal_profiles.csv')
o=pd.read_csv(a/'Figure_2_observed_2023.csv')
s11=d.pivot(index='month',columns=['disease','period'],values='seasonal_multiplier')
heading(sections[12][0],'Selected monthly multipliers for measles and dysentery in figure 3. The accompanying Table S11 CSV reports both fitted periods and observed 2023 values for all 17 diseases. Fitted profiles use weather adjustment. Observed 2023 values are daily average notifications scaled to the annual geometric mean of the 12 monthly daily averages. All profiles have geometric mean one.')
cols=[(ill,per) for ill in ('Measles','Dysentery') for per in ('2017–19','2020–22','Observed, 2023')]
table(['Month',*[ill+' '+per for ill,per in cols]],[[str(m),*[f'{s11.loc[m,c]:.3f}' for c in cols]] for m in range(1,13)],[60]+[100]*6)
story.append(PageBreak())
heading(sections[13][0],'M1 on the same 337 province-years and 17 outcomes. Population weights apply to the regression observations. Grid exposure definitions are held fixed. Global p values are adjusted across the three exposures within each weighting scheme.')
g=pd.read_csv(a/'Table_S12_weighted_global.csv').pivot(index='exposure',columns='weighted',values='q')
table(['Global heterogeneity across outcomes','Equal weight','Population weight'],[[v,pp(g.loc[k,False]),pp(g.loc[k,True])] for k,v in exposure.items()],[280,160,160])
story.append(Spacer(1,18))
heading('Enteric versus bloodborne or sexually transmitted outcomes','Ratio of temperature-related rate ratios per 1°C. Simultaneous intervals cover six group comparisons across three exposures (12 000 shared province-level multiplier draws).')
c=pd.read_csv(a/'Table_S12_group_contrasts.csv').query("first=='Enteric' and second.str.startswith('Blood') and exposure=='temperature_c'",engine='python')
table(['Province-year weights','Ratio (simultaneous 95% CI)'],[['Population' if r.weighted else 'Equal',fmt(r.rr,r.lo,r.hi)] for r in c.itertuples()],[280,260])
story.append(PageBreak())
heading(sections[14][0],'Scarlet fever and PM2.5. Ratios of rate ratios per 10 µg/m³ and the same 6.57 physicians per 10 000 contrast in previous-year density. The pooled model includes province and year indicators and provincial linear trends. Pointwise intervals use province-clustered scores. Period-specific estimates and their ratio come from one model.')
d=pd.read_csv(a/'Table_S13_period_check.csv')
table(['Model','Contrast','Province-years','Provinces','Ratio (95% CI)'],[[r.model,r.contrast,r.n,r.provinces,fmt(r.rr,r.lo,r.hi)] for r in d.itertuples()],[150,145,100,90,165])
story.append(Spacer(1,12))
story.append(phrase('Other years comprise 2017–19 and 2023. The period ratio compares 2020–22 with those other years. For 2023 outcomes, previous-year physician density is measured in 2022.'))
story.append(PageBreak())
heading(sections[15][0],'Extended window: 337 complete province-years across 31 jurisdictions. Entries are joint p values adjusted across four resource indicators within each timing and trend specification. The same interquartile resource contrasts as in the recent window were applied.')
v=pd.read_csv(a/'Table_S14_resource_window_joint.csv').set_index(['resource','prior_year','province_trends'])
table(['Resource','Current','Current + trends','Previous','Previous + trends'],[[label,*[pp(v.loc[(k,t,tr),'q']) for t,tr in [(False,False),(False,True),(True,False),(True,True)]]] for k,label in resources.items()],[185,115,115,115,115])
story.append(Spacer(1,18))
heading('Scarlet fever, PM2.5 and previous-year physician density','With province-specific trends, the ratio of rate ratios for 32.05 versus 25.48 physicians per 10 000 per 10 µg/m³ higher PM2.5 was 1.14 (pointwise 95% CI 1.00 to 1.29; adjusted p=0.596 across 204 comparisons). No individual comparison reached the corrected threshold in that specification. Full individual and joint results are supplied as CSV files.')
story.append(PageBreak())
heading(sections[16][0],'Peak-to-trough ratios from the fitted monthly profile in each window. The last column compares 2020–22 with 2017–19. Projected 95% intervals cover monthly contrasts within each disease, with no further adjustment across diseases. The CSV also includes all earlier splits, the longer reference window, adjustment specifications and HAC bandwidths.')
d=pd.read_csv(a/'Table_S15_amplitudes.csv').query("break_year==2020 and pre_years==3 and spec=='common_slopes' and hac==6").set_index('disease')
table(['Disease','2017–19','2020–22','Ratio (projected 95% CI)'],[[n,f'{d.loc[k].pre_peak_trough:.2f}',f'{d.loc[k].post_peak_trough:.2f}',fmt(d.loc[k].peak_trough_ratio_post_vs_pre,d.loc[k].projected_lower,d.loc[k].projected_upper)] for k,n in names.items()],[240,105,105,190])
story.append(PageBreak())
heading(sections[17][0],'Disease-specific province counts comparing mean annual notification rates in 2020–22 with 2017–19. A province contributes only with all six annual observations for that disease. Change is the later minus earlier rate per 100 000. Counts describe observed directions without individual province significance tests.')
d=pd.read_csv(a/'Table_S16_summary.csv').set_index('disease')
table(['Disease','Complete','Missing','Lower','Equal','Higher','Median change'],[[n,int(d.loc[k,'n']),31-int(d.loc[k,'n']),int(d.loc[k,'lower']),int(d.loc[k,'equal']),int(d.loc[k,'higher']),f"{d.loc[k,'median']:.2f}"] for k,n in names.items()],[240,70,70,65,65,65,95])
d=pd.read_csv(a/'Table_S17_quarter_shares.csv')
for spec,label in [('common_slopes','Adjusted for environmental anomalies'),('no_weather','Without environmental covariates')]:
    story.append(PageBreak())
    heading(sections[18][0]+' — '+label,'Difference in modelled share of annual notifications (2020–22 minus 2017–19), in percentage points. Approximate 95% simultaneous intervals cover the 68 contrasts within each specification. Shares use calendar days in a standard 365-day year. The accompanying CSV includes each window’s share.')
    sub=d[d.model==spec].set_index(['disease','quarter'])
    rows=[]
    for k,name in names.items():
        vals=[]
        for quarter in range(1,5):
            r=sub.loc[(k,quarter)]
            vals.append(f'{r.change:.1f} ({r.lower:.1f} to {r.upper:.1f})')
        rows.append([name,*vals])
    table(['Disease','January–March','April–June','July–September','October–December'],rows,[213,127,127,127,127])
def page(c,d):
    c.setFont('AppendixSans',8);c.setFillColor(colors.HexColor('#4d6170'))
    c.drawRightString(landscape(A4)[0]-35,22,str(d.page))
SimpleDocTemplate(str(root/'Appendix.pdf'),pagesize=landscape(A4),
                  leftMargin=36,rightMargin=36,topMargin=31,bottomMargin=35).build(story,onFirstPage=page,onLaterPages=page)
