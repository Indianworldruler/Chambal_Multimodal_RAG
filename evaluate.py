import argparse
from src.evaluation import evaluate,summary,routing,run_folder

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--approach',default='all',choices=['all','M1','M2','M3','M4'])
    p.add_argument('--limit',default=150,type=int)
    a=p.parse_args()
    try:
        df=evaluate(['M1','M2','M3','M4'] if a.approach=='all' else [a.approach],a.limit,
                    lambda done,total,msg:print(f'{done}/{total} {msg}',flush=True))
        print(summary(df).round(2))
        if 'M4' in set(df.approach):
            matrix,wrong,accuracy=routing(df)
            print('Router accuracy %:',accuracy,'\n',matrix,'\nMisclassified IDs:',wrong.question_id.tolist())
        print('Saved:',run_folder()/'evaluation_results.csv')
    except (ValueError,RuntimeError,OSError) as exc:
        p.exit(1,str(exc)+'\n')
