"""Supplied industrial case study, separate from the local experiment."""
import pandas as pd

MIX = {'text': .55, 'diagram': .30, 'table': .15}
PILOT = {'M1': (.88,.21,.52,.30), 'M2': (.88,.63,.70,.32), 'M3': (.84,.78,.81,1.60)}
VOLUME = 25000


def case_study():
    diagram_pages = round(9400*.31)
    caps = 4000+diagram_pages*.90
    indexing = [4000,caps,9000,None]
    # Both index types are needed for routing. Their shared cost is unspecified.
    params = dict(PILOT)
    params['M4'] = (PILOT['M2'][0],*PILOT['M3'][1:3],
                    MIX['text']*PILOT['M2'][3]+(1-MIX['text'])*PILOT['M3'][3])
    rows = []
    for (name,(t,d,b,price)),initial in zip(params.items(),indexing):
        accuracy = sum(rate*w for rate,w in zip((t,d,b), MIX.values()))
        rows.append([name,t*100,d*100,b*100,accuracy*100,price,price*VOLUME,
                     accuracy*VOLUME,initial])
    frame = pd.DataFrame(rows,columns=['Approach','Text %','Diagram %','Table %','Weighted %',
                         'INR/query','Monthly INR','Expected correct','Indexing INR']).set_index('Approach')
    delta = frame.loc['M3']-frame.loc['M2']
    return frame,dict(diagram_pages=diagram_pages,extra_monthly=delta['Monthly INR'],
                      extra_correct=delta['Expected correct'],per_extra=delta['Monthly INR']/delta['Expected correct'])


def sensitivity():
    frame,_ = case_study()
    rows = []
    for missed in [0,.10,.25,.50,1]:
        share = MIX['diagram']*missed
        loss = share*(PILOT['M3'][1]-PILOT['M2'][1])
        saving = VOLUME*share*(PILOT['M3'][3]-PILOT['M2'][3])
        rows.append([missed*100,frame.loc['M4','Weighted %']-100*loss,
                     frame.loc['M4','Monthly INR']-saving])
    return pd.DataFrame(rows,columns=['Diagram questions misrouted %','Weighted %','Monthly INR'])
